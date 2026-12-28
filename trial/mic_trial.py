"""A trial, not for main: how much of the microphone's sound arrives while Python is held up, in the middle of a
recording and at its end."""
import ctypes
import json
import os
import random
import struct
import subprocess
import sys
import threading
import time

import sounddevice as sd

sys.path.insert(0, "src")
sys.path.insert(0, "trial")
from where import jumps, macos_said, near, wall  # noqa: E402

from sayso import recorder  # noqa: E402

CA = ctypes.cdll.LoadLibrary("/System/Library/Frameworks/CoreAudio.framework/CoreAudio")
KEEPS = ctypes.PyDLL(None)      # calls through this keep the interpreter while they run


def prop(obj, selector, scope, fmt):
    address = ctypes.create_string_buffer(struct.pack(
        "III", int.from_bytes(selector.encode(), "big"), int.from_bytes(scope.encode(), "big"), 0), 12)
    size = ctypes.c_uint32(struct.calcsize(fmt))
    buf = ctypes.create_string_buffer(size.value)
    bad = CA.AudioObjectGetPropertyData(ctypes.c_uint32(obj), address, 0, None, ctypes.byref(size), buf)
    return None if bad else struct.unpack(fmt, buf.raw)


def busy(stop):
    n = 0
    while not stop.is_set():
        n += 1


def held(ms, pause):
    def run(stop):
        while not stop.is_set():
            KEEPS.usleep(int(ms * 1000))
            time.sleep(pause)
    return run


def stream(**more):
    return lambda cb: sd.InputStream(samplerate=16000, channels=1, dtype="float32", callback=cb, **more)


WAYS = {"as in main": stream(), "fetched": lambda cb: recorder._Microphone(16000, cb)}
LOADS = {"quiet": [], "python busy": [busy], "held 30 ms, 4 times a second": [held(30, 0.22)],
         "held 300 ms every second": [held(300, 0.7)]}


def take(way, load, seconds):
    got, first, last, calls, seen = 0, None, None, 0, []

    def cb(block, frames, when, status):
        nonlocal got, first, last, calls
        now = time.monotonic()
        first = now if first is None else first
        got, last, calls = got + frames, now, calls + 1
        seen.append((now, got))

    stop = threading.Event()
    s = WAYS[way](cb)
    s.start()
    time.sleep(0.5)
    threads = [threading.Thread(target=t, args=(stop,), daemon=True) for t in LOADS[load]]
    for t in threads:
        t.start()
    time.sleep(seconds)
    step = prop(prop(1, "dIn ", "glob", "I")[0], "fsiz", "inpt", "I")
    stop.set()
    for t in threads:
        t.join()
    time.sleep(0.6)
    t0 = time.monotonic()
    s.stop()
    s.close()
    closed = time.monotonic() - t0
    span = (last or 0) - (first or 0)
    gone = jumps(seen)
    print(json.dumps(dict(way=way, load=load, left_out=len(gone), left_out_ms=sum(g[1] for g in gone), first_ones=gone[:8], began=wall(first or t0))), flush=True)
    if way != "as in main":
        print("  macOS says:", macos_said(first or t0, last or t0)[:12], flush=True)
    return dict(way=way, load=load, step=step and step[0], calls_a_second=round(calls / span) if span else 0,
                lost_ms_a_second=round(1000 * (span - got / 16000) / span, 1) if span else None, close_ms=round(closed * 1000))


def ends(load, wait, times, tail=0.0):
    """How much of the sound that could have been there when a recording is stopped is missing from it, in
    ms: `times` recordings, stopped at any moment. `wait`: with catch_up(), as Sayso stops."""
    missing, waits, stop, began, odd = [], [], threading.Event(), time.monotonic(), []
    threads = [threading.Thread(target=t, args=(stop,), daemon=True) for t in LOADS[load]]
    for t in threads:
        t.start()
    r = recorder.Recorder(16000, 120)
    for n in range(times):
        seen = [0, 1e9]     # samples so far, the earliest moment the first one can have come
        came = []

        def tap(block, seen=seen, came=came):
            seen[0] += len(block)
            came.append((time.monotonic(), seen[0]))
            seen[1] = min(seen[1], time.monotonic() - seen[0] / 16000)

        r.level_tap = tap
        r.start()
        r.wait_ready(3)
        time.sleep(0.5 + random.random() * 0.3)
        time.sleep(tail)
        asked = time.monotonic()
        if wait:
            r.catch_up(0.3)
        waits.append(time.monotonic() - asked)
        got = len(r.stop())
        missing.append(1000 * (asked - seen[1] - got / 16000))
        gone = jumps(came)
        if wait and came and (missing[-1] > 2 or gone):
            odd.append(dict(gaps=[came[0][0] + g[0] for g in gone], n=n, missing_ms=round(missing[-1], 1), left_out=gone, stopped_after_s=round(asked - came[0][0], 2), wait_ms=round(1000 * waits[-1]), asked=wall(asked),
                            last=[[round(1000 * (t - asked)), k - before] for (t, k), (_, before) in list(zip(came[1:], came))[-5:]]))
    stop.set()
    for t in threads:
        t.join()
    r.close()
    if wait:
        said = macos_said(began, time.monotonic())
        for o in odd:
            o["macos_near_the_gap"] = [near(said, t) for t in o.pop("gaps")]
            print("  odd:", json.dumps(o), flush=True)
        print("  macOS says:", len(said), said[:12], flush=True)
    missing.sort()
    waits.sort()
    return dict(load=load, waits_for_the_last_sound=wait, stops=times, missing_ms_middle=round(missing[times // 2], 1),
                missing_ms_worst=round(missing[-1], 1), stops_missing_over_2_ms=sum(m > 2 for m in missing),
                wait_ms_middle=round(1000 * waits[times // 2], 1), wait_ms_longest=round(1000 * waits[-1], 1))


def many(way, times):
    """Open and close again and again with Python busy; one line per close that took over a second."""
    stop, slow, longest = threading.Event(), 0, 0.0
    for t in (busy, held(30, 0.1)):
        threading.Thread(target=t, args=(stop,), daemon=True).start()
    for n in range(times):
        heard = threading.Event()
        s = WAYS[way](lambda *a: heard.set())
        s.start()
        if not heard.wait(3):
            print(json.dumps(dict(way=way, dictation=n, no_sound_within_3_s=True)), flush=True)
        time.sleep(0.3)
        t0 = time.monotonic()
        s.stop()
        s.close()
        d = time.monotonic() - t0
        longest = max(longest, d)
        slow += d > 1
        print(json.dumps(dict(n=n)) if n % 50 == 0 else "", end="\n" if n % 50 == 0 else "", flush=True)
    stop.set()
    print(json.dumps(dict(way=way, times=times, closes_over_a_second=slow, longest_close_ms=round(longest * 1000))), flush=True)


def fresh(way):
    """A program of its own: three recordings, the first two stopped almost at once, each right after the other."""
    factory = (lambda rate, cb: sd.InputStream(samplerate=rate, channels=1, dtype="float32", callback=cb)) if way == "as in main" else None
    r = recorder.Recorder(16000, 120, stream_factory=factory)
    for n in range(3):
        r.start()
        if n == 2:
            r.wait_ready(3)
        time.sleep(random.random() * 0.06 + 0.2 * (n == 2))
        got = len(r.stop())
    r.close()
    print("sound" if got else "NO SOUND", flush=True)


def step():
    dev = prop(1, "dIn ", "glob", "I")
    return prop(dev[0], "fsiz", "inpt", "I")[0]


if __name__ == "__main__":
    part, *more = sys.argv[1:] or ["about"]
    if part == "about":
        d = prop(1, "dIn ", "glob", "I")[0]
        print("input device", d, "|", sd.query_devices(kind="input")["name"])
        print("rate", prop(d, "nsrt", "glob", "d"), "delay", prop(d, "ltnc", "inpt", "I"), "safety", prop(d, "saft", "inpt", "I"))
        seen = [step()]
        for _ in range(2):
            s = recorder._default_stream_factory(16000, lambda *a: None)
            seen.append(step())
            s.start()
            time.sleep(0.3)
            seen.append(step())
            s.stop()
            s.close()
            time.sleep(0.5)
            seen.append(step())
        print("step before, then opened, running, closed, twice:", seen, flush=True)
    elif part == "take":
        for way in WAYS:
            print(json.dumps(take(way, more[0], 8)), flush=True)
    elif part == "ends":
        for wait in (False, True):
            print(json.dumps(ends(more[0], wait, int(more[1]) if len(more) > 1 and wait else 40)), flush=True)
    elif part == "many":
        many("fetched", 100)
    elif part == "fresh":
        fresh(more[0])
    os._exit(0)
