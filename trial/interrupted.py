"""A trial, not for main: what a person gets when another program changes the microphone's rate in the middle of a
dictation, or the headset goes away. And how near a normal recording comes to that message.

Sayso's own session and recorder. Only the speech model (two words a second), the paste and History are stand-ins.
The other program is a process of its own (early_end.py). All read the same clock.

    python trial/interrupted.py SECONDS
"""
import collections
import ctypes
import itertools
import json
import os
import random
import select
import subprocess
import sys
import tempfile
import threading
import time

import daily
import early_end
import numpy as np
from early_end import CHANGE_S, ORDERS, WORDS, Other, spread, tally

KEEPS = ctypes.PyDLL(None)      # calls through this keep the interpreter while they run
AT_ONCE = 5                     # so many programs record at the same time
LONG_S, NULL_S = 4.8, 10.0      # a dictation, from the press to the stop
NULL = "44,100 and 48,000"
SERVICE = "the sound service starts again"      # all microphones are gone for a moment
PLAN = (["control"] * 3 + ["opens", "call"] * 3 + ["limit", "esc"] + ["stays"] * 12 + ["back"] * 16 + ["asks"] * 3
        + ["gone"] * 3 + [NULL] * 4 + ["control"] * 3 + [SERVICE] * 4)


def busy(over):
    while time.monotonic() < over:
        pass


def held(seconds, pause):
    def run(over):
        while time.monotonic() < over:
            KEEPS.poll(None, 0, int(seconds * 1000))
            time.sleep(pause)
    return run


LOADS = {"quiet": None, "python busy": busy, "held 0.3 s every second": held(0.3, 0.7), "held 2 s every 5 s": held(2, 3),
         "all cores busy": None}


def restarts_the_sound_service(at, done):
    assert os.environ.get("GITHUB_ACTIONS") == "true", "only on GitHub's Macs"
    early_end.sleep_until(at)
    subprocess.run(["sudo", "-n", "killall", "coreaudiod"], check=False)
    done.append(time.monotonic())


def say(what):
    ctypes.CDLL(None).fflush(None)      # PortAudio's own lines first
    print(json.dumps(what), flush=True)


class Near:
    """How near a recording comes to the message, by Sayso's own numbers."""

    def __init__(self):
        from sayso import recorder

        look, self.looks = recorder._Pace.look, []

        def noted(pace, sound, now, lost):
            what = look(pace, sound, now, lost)
            ahead = pace._sound - (now - pace._began)
            punctual = now - pace._late > recorder.WITHIN_S + recorder.LATE_S
            out = pace._highs[0][1] - ahead if pace._highs and punctual else 0.0
            self.looks.append((now, sound, ahead, ahead - pace._marks[0][1], pace._without, out, lost))
            return what

        recorder._Pace.look = noted

    def tell(self):
        """fast, silent, out: the most that counted towards a message, which comes at 1. more, less: the most that the
        sound gained on the time or fell behind it within five seconds, one step of the microphone included. lost: how
        often PortAudio said that it lost some."""
        looks, self.looks[:] = list(self.looks), []
        heard = [n for n, x in enumerate(looks) if x[1]]
        if not heard:
            return {}
        times, sound, ahead, fast, silent, out, lost = np.array(looks[heard[0]:], float).T
        before, more, less = ahead - sound, 0.0, 0.0
        for n, now in enumerate(times):
            since = np.searchsorted(times, now - 5)
            more = max(more, ahead[n] - before[since:n + 1].min())
            less = max(less, ahead[since:n + 1].max() - before[n])
        return {"fast": round(float(fast.max()), 3), "silent": round(float(silent.max()), 3), "out": round(float(out.max()), 3),
                "lost": int(lost.sum()), "more": round(float(more), 3),
                "less": round(float(less), 3), "late": round(float(np.diff(times).max(initial=0)), 3)}


# ---- recordings to which nothing happens ----------------------------------------------------------

def normal(load, seconds, number):
    from sayso import recorder
    from sayso.config import Config

    cfg, near, dice, ended = Config(), Near(), random.Random(number), []
    r = recorder.Recorder(cfg.audio.sample_rate, cfg.audio.max_seconds, open_timeout=cfg.audio.stall_seconds)
    r.prepare()
    r.on_limit = lambda: ended.append(r.interrupted)
    over = time.monotonic() + seconds
    if LOADS[load]:
        threading.Thread(target=LOADS[load], args=(over,), daemon=True).start()
    while (left := over - time.monotonic()) > 2:
        long = min(dice.choice([2, 2, 3, 3, 5, 5, 8, 13, 30, 60, 100]), left - 1)
        ended.clear()
        near.looks.clear()
        r.start()
        heard = r.wait_ready(8)
        begun = time.monotonic()
        time.sleep(long)
        r.catch_up(recorder.LAST_SOUND_WAIT_S)
        what, long = r.interrupted, time.monotonic() - begun
        kept = len(r.stop()) / 16000
        for thread in list(r._releasers):
            thread.join(8)
        say({"load": load, "heard": heard, "long": round(long, 3), "kept": round(kept, 3), "interrupted": what,
             "ended": len(ended), **near.tell()})
        time.sleep(dice.uniform(0.05, 0.5))
    say({"done": True})
    os._exit(0)


def normals(seconds):
    each, results = seconds / len(LOADS), []
    for load in LOADS:
        spins = f"import time\nover = time.monotonic() + {each}\nwhile time.monotonic() < over: pass"
        others = [subprocess.Popen([sys.executable, "-c", spins]) for _ in range(6 if load == "all cores busy" else 0)]
        ps = [subprocess.Popen([sys.executable, "-u", __file__, "normal", load, str(each), str(n)], stdout=subprocess.PIPE,
                               stderr=subprocess.STDOUT) for n in range(AT_ONCE)]
        for p in ps:
            try:
                said = p.communicate(timeout=each + 60)[0]
            except subprocess.TimeoutExpired:
                print(f"{load}: a program hangs", flush=True)
                p.kill()
                said = p.communicate()[0]
            for line in said.decode(errors="replace").splitlines():
                if line.startswith('{"load"'):
                    results.append(json.loads(line))
                elif "done" not in line:
                    print(f"{load}: {line[:200]}", flush=True)
        for p in others:
            p.wait()
        some = [x for x in results if x["load"] == load]
        for x in some:
            print(json.dumps(x), flush=True)
    return results


def about_normals(results):
    for load in [*LOADS, ""]:
        some = [x for x in results if x["load"] == load or not load]
        heard = [x for x in some if x.get("more") is not None]
        yield (f"{load or 'all'}: {len(some)} recordings, {len(some) - len(heard)} without any sound, "
               f"{sum(x['long'] for x in some) / 60:.1f} minutes, messages: {sum(bool(x['interrupted']) for x in some)}, "
               f"ended by itself: {sum(x['ended'] for x in some)}")
        for what, name in (("fast", "too much sound, as the rule counts it (1 is a message)"), ("silent", "no sound, the same"),
                           ("out", "too little sound, the same"),
                           ("more", "more sound than time within 5 s"), ("less", "less sound than time within 5 s"),
                           ("late", "longest time between two looks")):
            yield f"    {name}: {spread([x[what] for x in heard])}"
        yield f"    missing in the whole recording: {spread([x['long'] - x['kept'] for x in heard])}"


# ---- dictations to which something happens --------------------------------------------------------

def dictations(first, over, errors):
    import sounddevice as sd

    from sayso import recorder
    from sayso.app.bar_model import BarInput, BarModel
    from sayso.app.state import AppState
    from sayso.config import Config
    from sayso.refine.base import RefineResult
    from sayso.session import Session
    from sayso.stt.base import Transcript

    near, sound, records = Near(), {}, []

    def heard(block):
        if not sound:
            sound.update(first=time.monotonic(), step=len(block) / 16000)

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
    limit = r.max_frames
    session = Session(cfg, r, Model(), CleanUp(), Nothing(), Book(), Nothing(),
                      on_record=lambda rec: records.append((time.monotonic(), rec)), mic_status=lambda: recorder.MIC_GRANTED)

    def shown(rec):
        """The words in the recording bar and in the menu after this dictation."""
        state, bar = AppState(), BarModel()
        state.ready()
        bar.update(BarInput(ready=True, outcome=state.outcome()), 0.0)
        state.observe_record(rec)
        menu = state.snapshot()
        view = bar.update(BarInput(ready=True, outcome=state.outcome(), error=menu.error), 1.0)
        return f"{view.label}, {view.meta}" if view.meta else view.label, menu.status_line

    helper = Other()
    say({"portaudio": sd.get_portaudio_version()[1]})
    usual, null = daily.default_microphone(), next((d for d in daily.microphones() if daily.words(d, "lnam") == "Null Audio Device"), 0)
    for n in range(first, len(PLAN)):
        kind = PLAN[n]
        long = NULL_S if kind == NULL else LONG_S
        if time.monotonic() + long + 1 > over:
            break
        if kind == NULL and not null:
            continue
        microphone = null if kind == NULL else usual
        daily.choose(microphone)
        daily.soon(lambda chosen=microphone: daily.default_microphone() == chosen)
        sound.clear()
        records.clear()
        near.looks.clear()
        more, order = {}, {"what": "rate"} if kind == NULL else ORDERS.get(kind)
        if kind == "gone":
            helper.tell({"what": "plug in", "n": n})
            more = {"headset": helper.answer().get("headset", 0)}
        rate = daily.rate(daily.default_microphone())
        r.max_frames = 32000 if kind == "limit" else limit
        noticed, pressed = None, time.monotonic()
        session.start_recording()
        while not sound and time.monotonic() < pressed + 3:
            time.sleep(0.002)
        if order and sound:
            helper.tell(order | {"at": sound["first"] + CHANGE_S} | more)
        gone = []
        if kind == SERVICE and sound:
            threading.Thread(target=restarts_the_sound_service, args=(sound["first"] + CHANGE_S, gone)).start()
        while time.monotonic() < pressed + long and not records:
            if noticed is None and r.interrupted:
                noticed = time.monotonic()
            time.sleep(0.002)
        asked, active = time.monotonic(), r._stream is not None and r._stream._stream.active
        by_itself = bool(records)
        (session.cancel if kind == "esc" else session.stop_recording)()
        session.wait_idle(5)
        said, rec = records[-1] if records else (None, {})
        by = time.monotonic() + 8
        for thread in [*r._releasers, *r._abandoned]:
            thread.join(max(0, by - time.monotonic()))
        hangs = any(t.is_alive() for t in [*r._releasers, *r._abandoned])
        answer = helper.answer() if order and sound else {}
        changed = [at for at in answer.get("changed", []) if at] or gone
        begun, bar, menu = sound.get("first"), *(shown(rec) if rec and kind != "esc" else ("", ""))
        at = changed[0] if changed else None
        say({"n": n, "kind": kind, "rates": answer.get("rates") or [rate], "headset": more.get("headset"),
             "failed": answer.get("failed"), "changed": early_end.after(begun, at), "by_itself": by_itself, "active": active,
             "what": rec.get("interrupted"), "noticed": early_end.after(at, noticed), "said": early_end.after(at, said) if by_itself else None,
             "open": early_end.after(begun, said if by_itself else asked), "step": sound.get("step"), "kept": rec.get("audio_s"),
             "words": len((rec.get("refined") or "").split()), "status": rec.get("status"), "bar": bar, "menu": menu, "hangs": hangs,
             **near.tell()})
        if hangs:
            os._exit(3)
        if kind == SERVICE:
            say({"again": n + 1})       # PortAudio knows nothing of the new service: a new program for the next one
            os._exit(0)
        time.sleep(0.3)
    say({"done": True})
    helper.p.kill()
    os._exit(0)


def named(x):
    if x["kind"] in ("stays", "back", "asks", NULL) and len(x["rates"]) > 1:
        return f"{x['kind']}: {' to '.join(f'{r:,.0f}' for r in x['rates'])}"
    return x["kind"]


def about_dictations(results, refused):
    for kind in dict.fromkeys(named(x) for x in results):
        some = [x for x in results if named(x) == kind]
        heard = [x for x in some if x["open"] is not None]
        said = [x for x in some if x["what"]]
        yield f"\n{kind}: {len(some)} dictations, {len(some) - len(heard)} without any sound, {len(said)} with the message"
        yield f"  word: {tally(x['what'] for x in some)}. Ended by itself: {sum(x['by_itself'] for x in some)}"
        yield f"  from the change to our notice: {spread([x['noticed'] for x in some])}"
        yield f"  from the change to the message: {spread([x['said'] for x in some])}"
        yield f"  sound kept: {spread([x['kept'] for x in heard])}, words: {tally(x['words'] for x in some)}"
        yield (f"  of the time until the change, kept: "
               f"{spread([min(x['kept'] - x['step'], x['changed']) - x['changed'] for x in heard if x['changed'] and x['kept']])}")
        yield f"  time without its sound: {spread([x['open'] - (x['kept'] - x['step']) for x in heard if x['kept']])}"
        yield (f"  towards a message: too much {spread([x.get('fast') for x in some])}, none {spread([x.get('silent') for x in some])}, "
               f"too little {spread([x.get('out') for x in some])}")
        for sees, n in collections.Counter((x["bar"], x["menu"], x["status"]) for x in some).most_common():
            yield f"  {n} times a person sees: bar '{sees[0]}', menu '{sees[1]}', status {sees[2]}"
        yield f"  active at the end: {tally(x['active'] for x in some)}. Hangs: {sum(x['hangs'] for x in some)}. Refused by macOS: {refused[kind]}"
        yield f"  the other program failed: {tally(x['failed'] for x in some if x['failed'])}"


def happenings(over):
    results, refused, at, trouble, lately = [], collections.Counter(), 0, 0, 0
    microphone = daily.default_microphone()
    while at < len(PLAN) and time.monotonic() + 6 < over and trouble < 6:
        with tempfile.NamedTemporaryFile() as errors:
            p = subprocess.Popen([sys.executable, "-X", "faulthandler", "-u", __file__, "dictations", str(at), str(over), errors.name],
                                 stdout=subprocess.PIPE, stderr=errors)
            rest, done, again, why = b"", False, False, ""
            while True:
                if not select.select([p.stdout], [], [], early_end.QUIET_S)[0]:
                    why = f"dictation {at} ({PLAN[at]}) hangs"
                    print("\n".join([why, *("\n      ".join(["  " + t[0], *t[1:]]) for t in daily.all_threads(p.pid))]), flush=True)
                    p.kill()
                    break
                piece = os.read(p.stdout.fileno(), 65536)
                if not piece:
                    break
                *lines, rest = (rest + piece).split(b"\n")
                for line in lines:
                    print(line.decode(errors="replace"), flush=True)
                    lately += b"Error on line" in line
                    if line.startswith(b"{"):
                        x = json.loads(line)
                        done, again = done or "done" in x, again or "again" in x
                        if "kind" in x:
                            results.append(x)
                            refused[named(x)] += lately
                            at, lately = x["n"] + 1, 0
            code = p.wait()
            daily.tidy(microphone)
            errors.seek(0)
            said = errors.read().decode(errors="replace")
            print("\n".join(f"stderr, {n} times: {line}" for line, n in collections.Counter(said.splitlines()).most_common(12)), flush=True)
            if done:
                break
            if again:
                daily.soon(lambda: daily.default_microphone() and daily.rate(daily.default_microphone()), 20)
                time.sleep(2)
                continue
            trouble += 1
            print(why or f"dictation {at} ended the program with {code}", flush=True)
            if not (results and results[-1]["hangs"] and results[-1]["n"] == at - 1):
                at += 1
    return results, refused, trouble


def main(seconds):
    over = time.monotonic() + seconds
    if len(daily.rates(daily.default_microphone())) < 2:
        daily.choose(next((d for d in daily.microphones() if len(daily.rates(d)) > 1), daily.default_microphone()))
        time.sleep(1)
    for device in daily.microphones():
        print(f"{daily.words(device, 'lnam')}: {daily.rate(device):.0f} now, can do {[int(r) for r in daily.rates(device)]}"
              + (". Used here" if device == daily.default_microphone() else ""), flush=True)
    recordings = normals(seconds - 400)
    lines = ["recordings to which nothing happens", *about_normals(recordings)]
    print("\n".join(lines), flush=True)
    results, refused, trouble = happenings(over)
    lines += ["\n\ndictations to which something happens", *about_dictations(results, refused),
              f"\nprograms that hung or broke: {trouble}. Dictations: {len(results)} of {len(PLAN)}"]
    print("\n".join(lines), flush=True)
    with open(os.environ.get("GITHUB_STEP_SUMMARY", os.devnull), "a", encoding="utf-8") as summary:
        summary.write("```\n" + "\n".join(lines) + "\n```\n")


if __name__ == "__main__":
    if os.environ.get("GITHUB_ACTIONS") != "true":
        sys.exit("only on GitHub's Macs: this opens the microphone and changes the sound devices of the Mac")
    if sys.argv[1] == "normal":
        normal(sys.argv[2], float(sys.argv[3]), int(sys.argv[4]))
    elif sys.argv[1] == "dictations":
        dictations(int(sys.argv[2]), float(sys.argv[3]), sys.argv[4])
    else:
        main(float(sys.argv[1]))
