"""A trial, not for main: what is left of a dictation when another program changes the microphone's
rate in the middle of it, as a call or a music program can.

Each dictation goes through Sayso's own session and recorder. Only the speech model (two words a
second), the paste and History are stand-ins. The other program is a process of its own. Both read the
same clock.

    python trial/early_end.py SECONDS
"""
import collections
import ctypes
import itertools
import json
import os
import random
import select
import statistics
import struct
import subprocess
import sys
import tempfile
import threading
import time

import daily

LONG_S = 4.8        # a dictation, from the press to the stop
CHANGE_S = 1.5      # after its first sound
BACK_S = 0.3
QUIET_S = 25        # a program that says nothing for so long hangs
EARLY_S = 0.25      # a dictation that misses more than this has ended early
NAMES = {(False, True): "not started", (True, False): "runs", (False, False): "ended by itself", (True, True): "?"}
WORDS = ("alpha", "bravo", "charlie", "delta", "echo", "foxtrot", "golf", "hotel", "india", "kilo")

ORDERS = {          # what the other program does CHANGE_S after the first sound
    "control": None,
    "stays": {"what": "rate"},
    "back": {"what": "rate", "back": BACK_S},
    "opens": {"what": "open", "how": "plain"},
    "asks": {"what": "open", "how": "asks"},
    "call": {"what": "open", "how": "call"},
    "gone": {"what": "pull out"},
    "opening": {"what": "rate"},            # not after the first sound: while the microphone opens
    "goes on": {"what": "rate"},
    "goes on, back": {"what": "rate", "back": BACK_S},
}
MEANING = {
    "control": "nothing happens",
    "stays": "the rate changes once and stays",
    "back": f"the rate changes, and changes back {BACK_S} s later",
    "opens": "a second program opens the microphone at another rate",
    "asks": "a second program opens it and asks the microphone for that rate",
    "call": "a second program opens it with the voice processing of macOS, as calls do",
    "gone": "a headset is the microphone and is pulled out",
    "opening": "the rate changes up to 0.25 s after the press",
    "goes on": "as 'stays', and the microphone is opened again as soon as `active` says no",
    "goes on, back": "as 'back', and the microphone is opened again as soon as `active` says no",
}
PLAN = (["stays", "back", "control", "stays", "back"] * 15 + ["opens", "asks", "call"] * 3
        + ["gone", "goes on", "opening", "goes on, back", "opening"] * 4 + ["gone", "opening"] * 2)


def after(begun, at):
    return None if at is None or begun is None else round(at - begun, 3)


def sleep_until(at):
    while (left := at - time.monotonic()) > 0:
        time.sleep(left if left > 0.003 else 0)


# ---- the other program ----------------------------------------------------------------------------

def set_rate(device, to):
    """When the device had the new rate, None when it never had."""
    daily.write(device, "nsrt", struct.pack("d", to))
    return time.monotonic() if daily.soon(lambda: daily.rate(device) == to) else None


def changes(order):
    device = daily.default_microphone()
    was = daily.rate(device)
    to = next(r for r in daily.rates(device) if r != was)
    sleep_until(order["at"])
    done = [set_rate(device, to)]
    if order.get("back"):
        sleep_until(order["at"] + order["back"])
        done.append(set_rate(device, was))
    return {"changed": done, "rates": [was, to] + [was] * (len(done) - 1)}


def plugs_in(order):
    """The made-up device stands for the headset. The Mac's other microphone is below it."""
    microphone = daily.default_microphone()
    below = daily.words(([d for d in daily.microphones() if d != microphone] or [microphone])[0], "uid ")
    what, made = daily.description(f"{daily.HEADSET}{os.getpid()}.{order['n']}", below), ctypes.c_uint32(0)
    failed = daily.CA.AudioHardwareCreateAggregateDevice(what, ctypes.byref(made))
    daily.CF.CFRelease(what)
    headset = made.value
    chosen = not failed and daily.soon(lambda: daily.choose(headset) and daily.default_microphone() == headset)
    return {"headset": headset if chosen else 0}


def pulls_out(order):
    sleep_until(order["at"])
    daily.CA.AudioHardwareDestroyAggregateDevice(order["headset"])
    gone = daily.soon(lambda: daily.default_microphone() != order["headset"])
    return {"changed": [time.monotonic() if gone else None]}


def plain(device, sd):
    return sd.InputStream(samplerate=24000, channels=1)


def asks(device, sd):
    to = next(r for r in daily.rates(device) if r != daily.rate(device))
    return sd.InputStream(samplerate=to, channels=1,
                          extra_settings=sd.CoreAudioSettings(change_device_parameters=True))


class Call:
    """What programs for calls use: the microphone with the echo taken out by macOS."""

    def __init__(self, device, sd):
        from AVFoundation import AVAudioEngine

        self.engine = AVAudioEngine.alloc().init()
        done, error = self.engine.inputNode().setVoiceProcessingEnabled_error_(True, None)
        if not done:
            raise RuntimeError(f"no voice processing: {error}")

    def start(self):
        self.engine.inputNode().installTapOnBus_bufferSize_format_block_(0, 1024, None, lambda sound, when: None)
        self.engine.prepare()
        done, error = self.engine.startAndReturnError_(None)
        if not done:
            raise RuntimeError(f"it did not start: {error}")

    def stop(self):
        self.engine.stop()

    def close(self):
        self.engine = None


def opens(order):
    """Opens the microphone for two seconds, and watches the rate of the device all the time."""
    import sounddevice as sd

    device, over = daily.default_microphone(), threading.Event()
    seen = [(order["at"], daily.rate(device))]

    def watch():
        while not over.is_set():
            now = daily.rate(device)
            if now != seen[-1][1]:
                seen.append((time.monotonic(), now))
            time.sleep(0.003)

    watcher = threading.Thread(target=watch)
    watcher.start()
    failed = ""
    sleep_until(order["at"])
    try:
        stream = {"plain": plain, "asks": asks, "call": Call}[order["how"]](device, sd)
        stream.start()
        sleep_until(order["at"] + 2)
        stream.stop()
        stream.close()
    except Exception as e:  # noqa: BLE001 - the answer says so
        failed = f"{type(e).__name__}: {e}"[:200]
    time.sleep(0.2)
    over.set()
    watcher.join()
    return {"changed": [at for at, _ in seen[1:]], "rates": [r for _, r in seen], "failed": failed}


def other():
    print(json.dumps({"ready": True}), flush=True)
    for line in sys.stdin:
        order = json.loads(line)
        try:
            answer = {"rate": changes, "open": opens, "plug in": plugs_in, "pull out": pulls_out}[order["what"]](order)
        except Exception as e:  # noqa: BLE001 - the answer says so
            answer = {"failed": f"{type(e).__name__}: {e}"[:200]}
        print(json.dumps(answer), flush=True)


class Other:
    """The other program, seen from the dictations. It gets its order before the time comes."""

    def __init__(self):
        self.begin()

    def begin(self):
        self.p = subprocess.Popen([sys.executable, "-u", __file__, "other"], stdin=subprocess.PIPE,
                                  stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        self.rest = b""
        if "ready" not in (first := self.hear(20)):
            sys.exit(f"the other program does not start: {first}")

    def tell(self, order):
        self.p.stdin.write(json.dumps(order).encode() + b"\n")
        self.p.stdin.flush()

    def hear(self, seconds):
        said, over = [], time.monotonic() + seconds
        while True:
            while b"\n" in self.rest:
                line, self.rest = self.rest.split(b"\n", 1)
                if line.startswith(b"{"):
                    return json.loads(line) | ({"said": said[-3:]} if said else {})
                said.append(line.decode(errors="replace")[:160])
            if not select.select([self.p.stdout], [], [], max(0, over - time.monotonic()))[0]:
                return {"failed": "no answer", "said": said[-3:]}
            piece = os.read(self.p.stdout.fileno(), 65536)
            if not piece:
                return {"failed": "it ended", "said": said[-3:]}
            self.rest += piece

    def answer(self):
        answer = self.hear(12)
        if answer.get("failed") in ("no answer", "it ended"):
            self.p.kill()
            self.p.wait()
            self.begin()
        return answer


# ---- the dictations, in a program of their own ----------------------------------------------------

def dictations(first, over, errors):
    """One line of JSON for each. `errors` is the file that this program's stderr goes to."""
    import sounddevice as sd

    from sayso import recorder
    from sayso.app.bar_model import BarInput, BarModel
    from sayso.app.state import AppState
    from sayso.config import Config
    from sayso.refine.base import RefineResult
    from sayso.session import Session
    from sayso.stt.base import Transcript

    sound, ends, records, stops = {}, {}, [], []

    def heard(block):
        now = time.monotonic()
        if not sound:
            sound.update(first=now, first_step=len(block), frames=0)
        sound["frames"] += len(block)
        sound["last"] = now

    def keeps_the_answer(name):
        """sounddevice drops what PortAudio answers to a stop. Here it is kept, and dropped then."""
        plain = getattr(sd.InputStream, name)

        def step(stream, ignore_errors=True):
            try:
                plain(stream, ignore_errors=False)
                ends[name] = "ok"
            except sd.PortAudioError as e:
                ends[name] = str(e)[:100]
        return step

    for name in ("stop", "close"):
        setattr(sd.InputStream, name, keeps_the_answer(name))

    class Model:
        name = "stand-in"

        def transcribe(self, audio, sample_rate, language):
            words = itertools.islice(itertools.cycle(WORDS), round(2 * len(audio) / sample_rate))
            return Transcript(" ".join(words), "en", len(audio) / sample_rate, self.name)

    class CleanUp:
        name = "stand-in"

        def refine(self, text, mode):
            return RefineResult(text, False, "", self.name)

    class Nothing:
        """The paste, History and the sounds."""
        def __getattr__(self, name):
            return lambda *a: None

    class Book:
        enabled = True

        def append(self, rec):
            return None

    cfg = Config()
    r = recorder.Recorder(cfg.audio.sample_rate, cfg.audio.max_seconds, warn_seconds=cfg.audio.cap_warning_s,
                          open_timeout=cfg.audio.stall_seconds)
    r.prepare()
    r.level_tap = heard
    stop = r.stop

    def stop_and_say():
        try:
            audio = stop()
        except BaseException as e:
            stops.append(f"raised {type(e).__name__}")
            raise
        stops.append("returned")
        return audio

    r.stop = stop_and_say
    session = Session(cfg, r, Model(), CleanUp(), Nothing(), Book(), Nothing(), on_record=records.append,
                      mic_status=lambda: recorder.MIC_GRANTED)

    def shown(rec):
        """The words in the recording bar and in the menu after this dictation."""
        state, bar = AppState(), BarModel()
        state.ready()
        bar.update(BarInput(ready=True, outcome=state.outcome()), 0.0)
        state.observe_record(rec)
        menu = state.snapshot()
        view = bar.update(BarInput(ready=True, outcome=state.outcome(), error=menu.error), 1.0)
        return f"{view.label}, {view.meta}" if view.meta else view.label, menu.status_line

    def looks():
        """What PortAudio says about the stream that records now: active, stopped."""
        stream = r._stream
        return (stream._stream.active, stream._stream.stopped) if stream is not None else None

    def tell(order, at, **more):
        if order:
            helper.tell(order | {"at": at} | more)

    def dictation(kind, order, long, more):
        pressed = time.monotonic()
        if kind == "opening":
            tell(order, pressed + 0.03 + random.uniform(0, 0.25))
            sleep_until(pressed + 0.03)
            pressed = time.monotonic()
        states, opened = {}, threading.Event()

        def watch():
            while not opened.is_set():
                if (now := looks()) is not None:
                    states.setdefault(NAMES[now], round(time.monotonic() - pressed, 3))
                time.sleep(0.002)

        threading.Thread(target=watch).start()
        session.start_recording()
        opened.set()
        if kind != "opening" and sound:
            tell(order, sound["first"] + CHANGE_S, **more)
        count, not_active, before = 0, None, None
        while time.monotonic() < pressed + long and (now := looks()) is not None:
            count, before = count + 1, now
            if not now[0] and not_active is None:
                not_active = time.monotonic()
            time.sleep(0.005)
        asked = time.monotonic()
        before = looks() or before
        session.stop_recording()
        session.wait_idle(5)
        rec = records[-1]
        bar, menu = shown(rec)
        return asked, not_active, {
            "pressed": pressed, "opening": states, "active": before and before[0], "stopped": before and before[1], "looks": count,
            "kept": rec.get("audio_s"), "status": rec.get("status"), "code": rec.get("code"), "bar": bar, "menu": menu}

    def goes_on(kind, order, long, more):
        """What a cure could do: as soon as `active` says no, open the microphone again."""
        kept, failed, times, not_active, pressed = 0, [], 0, None, time.monotonic()
        r.start()
        if r.wait_ready(3):
            tell(order, sound["first"] + CHANGE_S, **more)
        while sound and time.monotonic() < sound["first"] + long:
            now = looks()
            if now is None or not now[0]:
                not_active = not_active or time.monotonic()
                kept += len(r.stop())
                times += 1
                try:
                    r.start()
                    r.wait_ready(1)
                except Exception as e:  # noqa: BLE001 - it tries again
                    failed.append(str(e)[:80])
                    time.sleep(0.02)
            time.sleep(0.005)
        asked, before = time.monotonic(), looks()
        r.catch_up(recorder.LAST_SOUND_WAIT_S)
        kept += len(r.stop())
        return asked, not_active, {"pressed": pressed, "active": before and before[0], "stopped": before and before[1],
                                   "kept": round(kept / 16000, 3), "opened_again": times, "not_opened": failed}

    helper = Other()
    print(json.dumps({"portaudio": sd.get_portaudio_version()[1]}), flush=True)
    said_before = os.path.getsize(errors)
    for n in range(first, len(PLAN)):
        kind = PLAN[n]
        long = {"gone": 3.2, "opening": 1.3, "goes on": 3.0, "goes on, back": 3.0}.get(kind, LONG_S)
        if time.monotonic() + long + 0.5 > over:
            break
        for thing in (sound, ends, records, stops):
            thing.clear()
        more, order = {}, ORDERS[kind]
        if kind == "gone":
            helper.tell({"what": "plug in", "n": n})
            more = {"headset": helper.answer().get("headset", 0)}
        rate = daily.rate(daily.default_microphone())
        asked, not_active, result = (goes_on if kind.startswith("goes on") else dictation)(kind, order, long, more)
        begun = sound.get("first")
        by = time.monotonic() + 8
        for thread in [*r._releasers, *r._abandoned]:
            thread.join(max(0, by - time.monotonic()))
        hangs = any(t.is_alive() for t in [*r._releasers, *r._abandoned])
        answer = helper.answer() if order and (begun or kind == "opening") else {}
        changed = [at for at in answer.get("changed", []) if at]
        with open(errors, encoding="utf-8", errors="replace") as file:
            file.seek(said_before)
            said = file.read()
        said_before = os.path.getsize(errors)
        result = {"n": n, "kind": kind, "rate": rate, "open_ms": r.last_open_ms, "first_ms": r.last_first_frame_ms,
                  "open": after(begun, asked), "changed": [after(begun, at) for at in changed],
                  "last": after(begun, sound.get("last")), "not_active": after(begun, not_active)} | result | {
            "first_step": sound.get("first_step", 0) / 16000, "recorder_stop": stops[-1:], "portaudio": dict(ends),
            "refused": [part.split("'")[1] for part in said.split("Error on line")[1:] if "'" in part],
            "said": [line for line in said.splitlines() if line.startswith("recorder:")], "hangs": hangs,
            "other": {k: v for k, v in answer.items() if k != "changed" and v}}
        result["press_to_change"] = after(result.pop("pressed"), min(changed, default=None))
        if kind == "gone" and not more["headset"]:
            result["failed"] = "no headset"
        print(json.dumps(result), flush=True)
        if hangs:
            os._exit(3)
    print(json.dumps({"done": True}), flush=True)
    helper.p.kill()
    os._exit(0)


# ---- all of them, and what came out ---------------------------------------------------------------

def spread(values, unit="s", times=1):
    values = sorted(v * times for v in values if v is not None)
    if not values:
        return "none"
    digits = 0 if unit == "ms" else 2
    return (f"{statistics.median(values):.{digits}f} {unit} ({values[0]:.{digits}f} to {values[-1]:.{digits}f}, "
            f"{len(values)} times)")


def missing(x):
    """Seconds between the first sound and the stop that are not in the recording."""
    if x["open"] is None or x["kept"] is None:
        return None
    return x["open"] - (x["kept"] - x["first_step"])


def tally(values):
    """How often each answer came, the most frequent first."""
    return ", ".join(f"{n} x {v}" for v, n in collections.Counter(map(str, values)).most_common()) or "none"


def told(results):
    for kind in dict.fromkeys(PLAN):
        some = [x for x in results if x["kind"] == kind]
        if not some:
            yield f"\n{kind}: not tried"
            continue
        heard = [x for x in some if x["open"] is not None]
        early = [x for x in heard if missing(x) > EARLY_S]
        hit = [x for x in heard if x["changed"]]
        noticed = [x["not_active"] - x["changed"][0] for x in hit if x["not_active"] is not None]
        last = [x["last"] - x["changed"][0] for x in hit]
        opened, kept = [x["open"] for x in heard], [x["kept"] for x in heard]
        yield f"\n{kind} ({MEANING[kind]}): {len(some)} dictations, {len(some) - len(heard)} without any sound"
        yield f"  ended early: {len(early)} of {len(heard)}"
        yield f"  from the first sound to the stop: {spread(opened)}"
        yield f"  sound kept: {spread(kept)}"
        yield f"  sound missing: {spread([missing(x) for x in heard])}"
        yield f"  while it opens: {tally(' > '.join(x['opening']) for x in some if 'opening' in x)}"
        yield f"  active, just before the stop: {tally(x['active'] for x in some)}"
        yield f"  stopped, just before the stop: {tally(x['stopped'] for x in some)}"
        yield f"  ended early, but active says yes: {sum(x['active'] is True for x in early)}"
        yield f"  active says no, but nothing is missing: {sum(x['active'] is False and x not in early for x in heard)}"
        yield f"  from the change to active saying no: {spread(noticed, 'ms', 1000)}"
        yield f"  from the change to the last sound: {spread(last, 'ms', 1000)}"
        yield f"  Sayso's stop: {tally(s for x in some for s in x['recorder_stop'])}"
        yield f"  PortAudio's stop: {tally(json.dumps(x['portaudio'], sort_keys=True) for x in some)}"
        yield f"  refused by macOS: {tally(x['refused'] for x in some)}"
        yield f"  hangs: {sum(x['hangs'] for x in some)}"
        if kind.startswith("goes on"):
            yield f"  opened again: {tally(x['opened_again'] for x in some)}"
            yield f"  could not open: {tally(f for x in some for f in x['not_opened'])}"
        else:
            for sees, n in collections.Counter((x["bar"], x["menu"], x["status"], x["code"]) for x in some).most_common():
                yield f"  {n} times a person sees: bar '{sees[0]}', menu '{sees[1]}', status {sees[2]}, code {sees[3]}"
        yield f"  rates: {tally(x['other'].get('rates') for x in some)}"
        yield f"  the other program failed: {tally(x['other']['failed'] for x in some if x['other'].get('failed'))}"
        yield f"  Sayso said: {tally(s for x in some for s in x['said'])}"


def main(seconds):
    over = time.monotonic() + seconds
    if len(daily.rates(daily.default_microphone())) < 2:
        daily.choose(next((d for d in daily.microphones() if len(daily.rates(d)) > 1), daily.default_microphone()))
        time.sleep(1)
    microphone = daily.default_microphone()
    for device in daily.microphones():
        print(f"{daily.words(device, 'lnam')}: {daily.rate(device):.0f} now, can do {[int(r) for r in daily.rates(device)]}"
              + (". Used here" if device == microphone else ""), flush=True)
    results, at, trouble = [], 0, 0
    while at < len(PLAN) and time.monotonic() + 6 < over and trouble < 6:
        with tempfile.NamedTemporaryFile() as errors:
            p = subprocess.Popen([sys.executable, "-X", "faulthandler", "-u", __file__, "dictations", str(at), str(over),
                                  errors.name], stdout=subprocess.PIPE, stderr=errors)
            rest, done, why = b"", False, ""
            while True:
                if not select.select([p.stdout], [], [], QUIET_S)[0]:
                    why = f"dictation {at} ({PLAN[at]}) hangs"
                    threads = ["\n      ".join(["  " + t[0], *t[1:]]) for t in daily.all_threads(p.pid)]
                    print("\n".join([why, *threads]), flush=True)
                    p.kill()
                    break
                piece = os.read(p.stdout.fileno(), 65536)
                if not piece:
                    break
                *lines, rest = (rest + piece).split(b"\n")
                for line in lines:
                    print(line.decode(), flush=True)
                    if line.startswith(b"{"):
                        x = json.loads(line)
                        done = done or "done" in x
                        if "kind" in x:
                            results.append(x)
                            at = x["n"] + 1
            code = p.wait()
            daily.tidy(microphone)
            if done:
                break
            trouble += 1
            errors.seek(0)
            print(why or f"dictation {at} ended the program with {code}", flush=True)
            print(errors.read().decode(errors="replace")[-3000:], flush=True)
            if not (results and results[-1]["hangs"] and results[-1]["n"] == at - 1):
                at += 1   # not this one again
    lines = [*told(results), f"\nprograms that hung or broke: {trouble}. Dictations: {len(results)} of {len(PLAN)}"]
    print("\n".join(lines), flush=True)
    with open(os.environ.get("GITHUB_STEP_SUMMARY", os.devnull), "a", encoding="utf-8") as summary:
        summary.write("```\n" + "\n".join(lines) + "\n```\n")


if __name__ == "__main__":
    if os.environ.get("GITHUB_ACTIONS") != "true":
        sys.exit("only on GitHub's Macs: this opens the microphone and changes the sound devices of the Mac")
    if sys.argv[1] == "other":
        other()
    elif sys.argv[1] == "dictations":
        dictations(int(sys.argv[2]), float(sys.argv[3]), sys.argv[4])
    else:
        main(float(sys.argv[1]))
