"""A trial, not for main: recordings while something happens to the microphone, as in daily life.

    rate    another program sets the microphone to another rate, as a call or a music program does
    gone    a headset is plugged in, becomes the microphone, and is pulled out again

Each in turns with the PortAudio of the sounddevice package ("package") and with the one out of the
finished app ("app"). A round is a program of its own with Sayso's own recorder, and nothing in it
changes the microphone's step. When a round stands still, the other program is stopped. When it says
nothing after that either, it hangs. Then all its threads are printed, and what macOS knows about who
holds the lock that others wait for.

    python trial/daily.py rate|gone MINUTES
"""
import collections
import ctypes
import itertools
import json
import os
import plistlib
import random
import re
import select
import struct
import subprocess
import sys
import tempfile
import threading
import time

sys.path.insert(0, "src")
QUIET_S = 10        # a round that says nothing for so long stands still
LATE_S = 6          # what takes so long inside a round is told by the round itself
LIBRARIES = ("package", "app")
RATES = (8000.0, 16000.0, 24000.0, 32000.0, 44100.0, 48000.0, 88200.0, 96000.0)
SYSTEM = 1
HEADSET = "trial.headset."

CA = ctypes.CDLL("/System/Library/Frameworks/CoreAudio.framework/CoreAudio")
CF = ctypes.CDLL("/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation")
ID, AT, LONG = ctypes.c_uint32, ctypes.c_void_p, ctypes.c_long
CA.AudioObjectGetPropertyDataSize.argtypes = [ID, AT, ID, AT, AT]
CA.AudioObjectGetPropertyData.argtypes = [ID, AT, ID, AT, AT, AT]
CA.AudioObjectSetPropertyData.argtypes = [ID, AT, ID, AT, ID, AT]
CA.AudioHardwareCreateAggregateDevice.argtypes = [AT, AT]
CA.AudioHardwareDestroyAggregateDevice.argtypes = [ID]
CF.CFDataCreate.argtypes, CF.CFDataCreate.restype = [AT, ctypes.c_char_p, LONG], AT
CF.CFPropertyListCreateWithData.argtypes = [AT, AT, ctypes.c_ulong, AT, AT]
CF.CFPropertyListCreateWithData.restype = AT
CF.CFStringGetCString.argtypes = [AT, ctypes.c_char_p, LONG, ID]
CF.CFRelease.argtypes = [AT]


# ---- the sound devices of the Mac -----------------------------------------------------------------

def address(selector, scope):
    return struct.pack("III", *(int.from_bytes(name.encode(), "big") for name in (selector, scope)), 0)


def read(thing, selector, scope="glob"):
    """A property as bytes, none when it can't be read."""
    where, size = address(selector, scope), ID(0)
    if CA.AudioObjectGetPropertyDataSize(thing, where, 0, None, ctypes.byref(size)):
        return b""
    data = ctypes.create_string_buffer(max(size.value, 1))
    if CA.AudioObjectGetPropertyData(thing, where, 0, None, ctypes.byref(size), data):
        return b""
    return data.raw[:size.value]


def write(thing, selector, data):
    return CA.AudioObjectSetPropertyData(thing, address(selector, "glob"), 0, None, len(data), data) == 0


def words(thing, selector):
    data = read(thing, selector)
    if len(data) != 8:
        return ""
    ref, text = struct.unpack("Q", data)[0], ctypes.create_string_buffer(512)
    CF.CFStringGetCString(ref, text, 512, 0x08000100)
    CF.CFRelease(ref)
    return text.value.decode()


def rate(device):
    data = read(device, "nsrt")
    return struct.unpack("d", data)[0] if len(data) == 8 else 0.0


def rates(device):
    data = read(device, "nsr#")
    limits = struct.unpack(f"{len(data) // 8}d", data)
    return [r for r in RATES if any(low <= r <= high for low, high in zip(limits[::2], limits[1::2]))]


def microphones():
    data = read(SYSTEM, "dev#")
    return [d for d in struct.unpack(f"{len(data) // 4}I", data) if read(d, "stm#", "inpt")]


def default_microphone():
    data = read(SYSTEM, "dIn ")
    return struct.unpack("I", data)[0] if len(data) == 4 else 0


def choose(device):
    return write(SYSTEM, "dIn ", struct.pack("I", device))


def soon(happens, seconds=1.0):
    over = time.monotonic() + seconds
    while time.monotonic() < over:
        if happens():
            return True
        time.sleep(0.005)
    return False


# ---- the other program on the Mac -----------------------------------------------------------------

def changes_the_rate(note):
    microphone = default_microphone()
    able = rates(microphone)
    while True:
        time.sleep(random.uniform(0.05, 0.6))
        now = rate(microphone)
        other = random.choice([r for r in able if r != now])
        write(microphone, "nsrt", struct.pack("d", other))
        note(b"c" if soon(lambda: rate(microphone) == other) else b"x")


def description(uid, below):
    """What macOS needs to know about a made-up device on top of the microphone `below`."""
    text = plistlib.dumps({"uid": uid, "name": "Headset", "subdevices": [{"uid": below}],
                           "master": below, "private": 0})
    data = CF.CFDataCreate(None, text, len(text))
    what = CF.CFPropertyListCreateWithData(None, data, 0, None, None)
    CF.CFRelease(data)
    return what


def comes_and_goes(note):
    """The made-up device stands for the headset. The Mac's other microphone is below it."""
    microphone = default_microphone()
    below = words(([d for d in microphones() if d != microphone] or [microphone])[0], "uid ")
    for n in itertools.count():
        what, made = description(f"{HEADSET}{os.getpid()}.{n}", below), ID(0)
        failed = CA.AudioHardwareCreateAggregateDevice(what, ctypes.byref(made))
        CF.CFRelease(what)
        headset = made.value
        chosen = not failed and soon(lambda: choose(headset) and default_microphone() == headset)
        time.sleep(random.uniform(0.3, 1.2))
        if not failed:
            CA.AudioHardwareDestroyAggregateDevice(headset)
        if not soon(lambda: default_microphone() == microphone):
            choose(microphone)
        note(b"c" if chosen else b"x")
        time.sleep(random.uniform(0.1, 0.8))


def tidy(microphone):
    for device in microphones():
        if words(device, "uid ").startswith(HEADSET):
            CA.AudioHardwareDestroyAggregateDevice(device)
    if default_microphone() != microphone:
        choose(microphone)


# ---- one round, in a program of its own -----------------------------------------------------------

def recordings(times):
    """Short recordings. One sign each: # it heard something, ~ it heard nothing, ^ none opened."""
    import sounddevice as sd

    from sayso import recorder

    print(sd.get_portaudio_version()[1].split("revision ")[-1], end=" ", flush=True)
    doing, ending, heard_at = ["start", time.monotonic()], {}, [float("-inf")]
    finish = recorder.Recorder._finish

    def noted(stream):
        """As the change with the button Restart Sayso does it: every end is noted while it runs."""
        if stream is not None:
            this = object()
            ending[this] = time.monotonic()
            try:
                finish(stream)
            finally:
                del ending[this]

    def ends_come(seconds):
        """Waits for ends that already run for so long. One that doesn't come at all is a hang."""
        while any(time.monotonic() - b > 15 - seconds for b in list(ending.values())):
            if any(time.monotonic() - b > 15 for b in list(ending.values())):
                print("\nan end has not come after 15 seconds", flush=True)
                time.sleep(1000)
            time.sleep(0.05)

    def watch():
        told = None
        while True:
            time.sleep(0.25)
            (what, since), now, began = doing, time.monotonic(), list(ending.values())
            oldest = max((now - b for b in began), default=0)
            if max(now - since, oldest) > LATE_S and told != since:
                told = since
                noticed = any(b >= heard_at[0] and now - b >= 3 for b in began)
                print(f"\nNO PROGRESS: '{what}' for {now - since:.0f} s, {len(began)} ends still run, the "
                      f"oldest for {oldest:.0f} s. Restart Sayso would notice: {noticed}", flush=True)

    recorder.Recorder._finish = staticmethod(noted)
    threading.Thread(target=watch, daemon=True).start()
    r = recorder.Recorder(16000, 120)
    r.prepare()
    for _ in range(times):
        ends_come(0)
        doing[:] = "open", time.monotonic()
        try:
            r.start()
        except Exception as e:  # noqa: BLE001 - a microphone that has just gone cannot be opened
            print(f"^[{str(e)[:70]}]", end="", flush=True)
            time.sleep(0.05)
            continue
        doing[:] = "wait for sound", time.monotonic()
        heard = r.wait_ready(1.5)
        if heard:
            heard_at[0] = time.monotonic()
        time.sleep(random.uniform(0.05, 0.35))
        doing[:] = "the last sound", time.monotonic()
        r.catch_up(0.3)
        doing[:] = "let go", time.monotonic()
        r.stop()
        print("#" if heard else "~", end="", flush=True)
        time.sleep(random.choice((0, 0, 0, 0.05)))
    doing[:] = "the last end", time.monotonic()
    ends_come(15)
    doing[:] = "close", time.monotonic()
    r.close()


# ---- a round that hangs ---------------------------------------------------------------------------

FRAME = re.compile(r"^[ +!:|]*\d+ (.+?)  \(in ([^)]+)\)")


def all_threads(pid):
    said = subprocess.run(["/usr/bin/sample", str(pid), "1", "-mayDie"], capture_output=True, text=True,
                          check=False).stdout
    threads = []
    for line in said.split("Call graph:")[-1].split("Total number in stack")[0].splitlines():
        if " Thread_" in line:
            threads.append([re.sub(r"  +", "  ", line.strip(" +!:|"))])
        elif threads and (frame := FRAME.match(line)):
            place = "... Python ..." if "ython" in frame[2] else f"{frame[1]} ({frame[2]})"
            if place != "... Python ..." or place != threads[-1][-1]:
                threads[-1].append(place)
    return threads


def place_of(threads):
    """Which hang this is. The sound thread of macOS tells it."""
    for thread in map(" ".join, threads):
        if "startStopCallback" in thread:
            return "at the place that the cure mends"
        if "AudioIOProc" in thread and "AudioOutputUnitStop" in thread:
            return "at the second place, where the sound thread stops the microphone"
    return "at another place"


def who_waits_for_whom(pid):
    """macOS knows which thread holds a lock. It writes thread numbers in another way than `sample`."""
    with tempfile.TemporaryDirectory() as folder:
        file = os.path.join(folder, "report.txt")
        try:
            subprocess.run(["sudo", "/usr/sbin/spindump", str(pid), "1", "10", "-onlyTarget", "-noBinary",
                            "-o", file], capture_output=True, timeout=120, check=False)
            subprocess.run(["sudo", "chmod", "a+r", file], check=False)
            with open(file, encoding="utf-8", errors="replace") as report:
                lines = report.read().splitlines()
        except (OSError, subprocess.TimeoutExpired) as e:
            return f"  no report: {e}"
    start = next((n for n, line in enumerate(lines) if re.search(r"^ *Thread 0x", line)), 0)
    kept = [line for line in lines[start:] if re.search(r"^ *Thread 0x|blocked|owned|waiting", line)]
    if not any(re.search(r"blocked|owned|waiting", line) for line in kept):
        kept = lines[start:start + 250]
    return "\n".join("  " + re.sub(r"\b0x([0-9a-f]{2,8})\b", lambda m: f"{m[0]} (Thread_{int(m[1], 16)})",
                                   re.sub(r" {3,}", "  ", line.strip()))[:260] for line in kept)


# ---- all rounds -----------------------------------------------------------------------------------

def one_round(kind, library, times, show):
    """What the round said, what the other program did, and how it hung or broke, if it did."""
    with tempfile.NamedTemporaryFile() as changes:
        other = subprocess.Popen([sys.executable, __file__, "other", kind, changes.name])
        p = subprocess.Popen([sys.executable, "-X", "faulthandler", "-u", __file__, "recordings", str(times)],
                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                             env={**os.environ, "PYTHONPATH": f"with/{library}"})
        said, trouble = b"", ""
        while True:
            if not select.select([p.stdout], [], [], QUIET_S)[0]:
                if other.poll() is None:
                    other.kill()
                    other.wait()
                    print("\nit stands still, so the other program is stopped", flush=True)
                    continue
                threads = all_threads(p.pid)
                trouble = "hangs " + place_of(threads)
                print(f"\nHANGS. It {trouble}", flush=True)
                if show:
                    print("All its threads:\n" + "\n".join("\n      ".join(["\n  " + t[0], *t[1:]]) for t in threads)
                          + "\n\nWho waits for whom, from macOS:\n" + who_waits_for_whom(p.pid), flush=True)
                p.kill()
                break
            piece = os.read(p.stdout.fileno(), 65536)
            if not piece:
                break
            said += piece
            sys.stdout.buffer.write(piece)
            sys.stdout.flush()
        code = p.wait()
        other.kill()
        other.wait()
        done = changes.read()
    return said.decode(errors="replace"), done, trouble or (f"ended with {code}" if code else "")


def main(kind, minutes):
    if kind == "rate" and len(rates(default_microphone())) < 2:
        choose(next((d for d in microphones() if len(rates(d)) > 1), default_microphone()))
        time.sleep(1)
    microphone = default_microphone()
    for device in microphones():
        print(f"{words(device, 'lnam')}: {rate(device):.0f} now, can do {[int(r) for r in rates(device)]}"
              + (". Used here" if device == microphone else ""), flush=True)
    if kind == "rate" and len(rates(microphone)) < 2:
        print("NOT TRIED: no microphone here has two rates")
        return False
    counted = {library: collections.Counter() for library in LIBRARIES}
    troubles = {library: [] for library in LIBRARIES}
    over = time.monotonic() + 60 * minutes
    while time.monotonic() < over:
        for library in LIBRARIES:
            print(f"\n==> {kind}, {library}: ", end="", flush=True)
            text, done, trouble = one_round(kind, library, 60, show=len(troubles[library]) < 3)
            tidy(microphone)
            told = re.findall(r"NO PROGRESS: (.*)", text)
            counted[library].update(
                rounds=1, heard=text.count("#"), heard_nothing=text.count("~"), not_opened=text.count("^"),
                refused=text.count("Error on line"), microphone_stopped=text.count("the microphone stopped"),
                changes=done.count(b"c"), failed_changes=done.count(b"x"), hangs=trouble.startswith("hangs"),
                broken=trouble.startswith("ended"), slow=len(told) - trouble.startswith("hangs"))
            if trouble:
                troubles[library].append(f"round {counted[library]['rounds']}: {trouble}. {' '.join(told[-1:])}")
    for library in LIBRARIES:
        lines = [f"{kind}, {library}: {json.dumps(counted[library])}", *troubles[library]]
        print("\n" + "\n    ".join(lines), flush=True)
        with open(os.environ.get("GITHUB_STEP_SUMMARY", os.devnull), "a", encoding="utf-8") as summary:
            summary.write("\n\n".join(lines) + "\n\n")
    return not troubles["app"]


if __name__ == "__main__":
    if os.environ.get("GITHUB_ACTIONS") != "true":
        sys.exit("only on GitHub's Macs: this changes the sound devices of the Mac")
    if sys.argv[1] == "recordings":
        recordings(int(sys.argv[2]))
        print(" done", flush=True)
        os._exit(0)
    if sys.argv[1] == "other":
        with open(sys.argv[3], "ab", buffering=0) as log:
            {"rate": changes_the_rate, "gone": comes_and_goes}[sys.argv[2]](log.write)
    sys.exit(0 if main(sys.argv[1], float(sys.argv[2])) else 1)
