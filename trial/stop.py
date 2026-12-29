"""A trial, not for main: does the end of a recording hang, and is all of the sound kept?

The same recordings, made with Sayso's own recorder, with three copies of PortAudio: the one in the
sounddevice package ("package"), 19.7.0 as we build it but without the cure ("uncured"), and the
one for the app ("cured"). Every part is a program of its own. When one says nothing for 25 seconds,
it hangs, and macOS's `sample` shows where its threads wait.

    python trial/stop.py control | cured | app | plain | sound
"""
import ctypes
import json
import os
import random
import resource
import select
import struct
import subprocess
import sys
import time

sys.path.insert(0, "src")
SILENT_S = 25
CA = ctypes.cdll.LoadLibrary("/System/Library/Frameworks/CoreAudio.framework/CoreAudio")
KEEPS = ctypes.PyDLL(None)      # calls through this keep Python's interpreter while they run


# ---- one part, in a program of its own ------------------------------------------------------------

def device_property(device, selector, scope, value, write=False):
    address = ctypes.create_string_buffer(
        struct.pack("III", *(int.from_bytes(name, "big") for name in (selector, scope)), 0), 12)
    size = ctypes.c_uint32(ctypes.sizeof(value))
    if write:
        return CA.AudioObjectSetPropertyData(ctypes.c_uint32(device), address, 0, None, size,
                                             ctypes.byref(value)) == 0
    return CA.AudioObjectGetPropertyData(ctypes.c_uint32(device), address, 0, None, ctypes.byref(size),
                                         ctypes.byref(value)) == 0


def shorten_steps(device):
    """Ask for sound every 10 ms. macOS tells every stream on the device, also one that is just
    stopping, and that is the moment at which a stop can hang. True when it was changed."""
    rate, step = ctypes.c_double(0), ctypes.c_uint32(0)
    device_property(device, b"nsrt", b"glob", rate)
    device_property(device, b"fsiz", b"inpt", step)
    shorter = ctypes.c_uint32(round(rate.value * 0.01))
    if not 0 < shorter.value < step.value:
        return False
    return device_property(device, b"fsiz", b"inpt", shorter, write=True)


def recordings(times, way):
    """Short recordings, most of them right after each other. `way` "steps": with `shorten_steps`."""
    import sounddevice as sd

    from sayso import recorder

    print(sd.get_portaudio_version()[1], "|", sd._libname, "|", sd.query_devices(kind="input")["name"],
          flush=True)
    changed = 0
    if way == "steps":
        opens = recorder._Microphone.__init__

        def opens_and_shortens(self, *args):
            nonlocal changed
            opens(self, *args)
            changed += shorten_steps(recorder._default_input_device())

        recorder._Microphone.__init__ = opens_and_shortens
    r = recorder.Recorder(16000, 120)
    silent, missing, closing, memory = 0, [], {}, 0
    for n in range(times):
        seen = [0, 1e9]     # samples so far, and the earliest moment the first one can have come

        def tap(block, seen=seen):
            seen[0] += len(block)
            seen[1] = min(seen[1], time.monotonic() - seen[0] / 16000)

        r.level_tap = tap
        r.start()
        silent += not r.wait_ready(3)
        time.sleep(0.2 + random.random() * 0.1)
        asked = time.monotonic()
        r.catch_up(0.3)
        kept = len(r.stop())
        missing.append(1000 * (asked - seen[1] - kept / 16000))
        print("#", end="" if (n + 1) % 100 else "\n", flush=True)
        now = time.monotonic()
        closing = {t: closing.get(t, now) for t in r._releasers + r._abandoned if t.is_alive()}
        if closing and now - min(closing.values()) > 10:
            print("\nthe end of a recording has not come after 10 seconds", flush=True)
            time.sleep(1000)
        time.sleep(random.choice((0, 0, 0, 0.05)))
        if n == 99:
            memory = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    r.close()
    missing.sort()
    grown = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss - memory if memory else 0
    print("\n" + json.dumps({
        "recordings": times, "without_sound": silent, "steps_changed": changed,
        "missing_ms_middle": round(missing[times // 2], 1), "missing_ms_worst": round(missing[-1], 1),
        "missing_over_2_ms": sum(m > 2 for m in missing), "memory_grown_kb": grown // 1024}), flush=True)


def long(seconds, load):
    """One recording: how many thousandths of a second are lost in every second. `load` "held":
    Python can't run for 0.3 s once a second. "planted": 10 ms a second are thrown away here, to
    see that the measurement notices."""
    from sayso import recorder

    came = []
    m = recorder._Microphone(16000, lambda block, frames, *_: came.append((time.monotonic(), frames)))
    m.start()
    over = time.monotonic() + seconds
    while time.monotonic() < over:
        if load == "held":
            KEEPS.usleep(300_000)
        time.sleep(0.7)
        print("#", end="", flush=True)
    time.sleep(0.6)
    m.stop()
    m.close()
    span = came[-1][0] - came[0][0]
    kept = sum(frames for _, frames in came[1:]) / 16000
    if load == "planted":
        kept -= 0.01 * span
    print("\n" + json.dumps({"seconds": round(span), "load": load,
                             "lost_ms_a_second": round(1000 * (span - kept) / span, 2)}), flush=True)


# ---- all parts ------------------------------------------------------------------------------------

def waiting_threads(pid):
    """Where the threads of the program are that went into PortAudio, from macOS's `sample`."""
    said = subprocess.run(["/usr/bin/sample", str(pid), "2", "-mayDie"], capture_output=True, text=True,
                          check=False).stdout
    threads = []
    for line in said.split("Total number in stack")[0].splitlines():
        if " Thread_" in line:
            threads.append([line])
        elif threads and ("libportaudio" in line or len(threads[-1]) > 1):
            threads[-1].append(line)
    return "\n".join(line[:150] for lines in threads if len(lines) > 1 for line in lines)


def part(library, *args):
    """Run one part. Gives its figures, or how many recordings it made before it hung."""
    print(f"\n==> {library}: {' '.join(map(str, args))}", flush=True)
    p = subprocess.Popen([sys.executable, "-u", __file__, "one", *map(str, args)], stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, env={**os.environ, "PYTHONPATH": f"with/{library}"})
    said = b""
    while True:
        if not select.select([p.stdout], [], [], SILENT_S)[0]:
            figures = {"HANGS_AFTER": said.count(b"#")}
            print("\nHANGS. Its threads inside PortAudio:\n" + waiting_threads(p.pid), flush=True)
            p.kill()
            break
        piece = os.read(p.stdout.fileno(), 65536)
        if not piece:
            lines = [line for line in said.decode().splitlines() if line.startswith("{")]
            figures = json.loads(lines[-1]) if p.wait() == 0 and lines else {"ENDED_WITH": p.wait()}
            break
        said += piece
        sys.stdout.buffer.write(piece)
        sys.stdout.flush()
    p.wait()
    line = f"{library}: {' '.join(map(str, args))}: {json.dumps(figures)}"
    print(line, flush=True)
    with open(os.environ.get("GITHUB_STEP_SUMMARY", os.devnull), "a", encoding="utf-8") as summary:
        summary.write(line + "\n\n")
    return figures


def control():
    """Both copies without the cure have to hang, or the trial proves nothing."""
    hung = {}
    for library in ("package", "uncured"):
        for _ in range(4):
            hung[library] = "HANGS_AFTER" in part(library, "recordings", 100, "steps")
            if hung[library]:
                break
    return all(hung.values())


def cured():
    figures = part("cured", "recordings", 1200, "steps")
    return figures.get("recordings") == 1200 and figures["steps_changed"] > 1000


def app():
    """The very file that is in the finished app."""
    figures = part("app", "recordings", 300, "steps")
    return figures.get("recordings") == 300 and figures["steps_changed"] > 250


def plain():
    """In turns, so that both copies meet the same Mac."""
    ok = True
    for _ in range(4):
        ok &= part("cured", "recordings", 300, "plain").get("recordings") == 300
        part("package", "recordings", 150, "plain")
    return ok


def sound():
    part("cured", "long", 60, "planted")
    lost = [part(library, "long", 60, load).get("lost_ms_a_second", 99)
            for load in ("free", "held") for library in ("package", "cured")]
    return max(lost) < 99


PARTS = {"control": control, "cured": cured, "app": app, "plain": plain, "sound": sound}

if __name__ == "__main__":
    if sys.argv[1] == "one":
        {"recordings": recordings, "long": long}[sys.argv[2]](int(sys.argv[3]), sys.argv[4])
        os._exit(0)
    sys.exit(0 if PARTS[sys.argv[1]]() else 1)
