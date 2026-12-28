"""A trial, not for main: one recording right after the other, so that a microphone opens while the last one is still closing. Three ways to record. When a way hangs, the program's own stacks and macOS's `sample` say where."""
import faulthandler
import json
import os
import subprocess
import sys
import time

sys.path.insert(0, "src")
WAYS = ("as in main", "thread of our own", "and steps of 10 ms")


def run(way, pause, times):
    import sounddevice as sd

    from sayso import recorder

    faulthandler.dump_traceback_later(45, exit=False)
    if way == WAYS[1]:
        recorder._shorten_steps = lambda device: None
    factory = (lambda rate, cb: sd.InputStream(samplerate=rate, channels=1, dtype="float32", callback=cb)) if way == WAYS[0] else None
    r = recorder.Recorder(16000, 120, stream_factory=factory)
    silent = failed = 0
    slowest = 0.0
    for n in range(times):
        began = time.monotonic()
        try:
            r.start()
        except Exception as e:  # noqa: BLE001
            failed += 1
            print("  ", n, type(e).__name__, str(e)[:150], flush=True)
            time.sleep(0.3)
            continue
        opened = time.monotonic() - began
        slowest = max(slowest, opened)
        silent += not r.wait_ready(3)
        time.sleep(0.25)
        r.stop()
        time.sleep(pause)
        if n % 10 == 0:
            print("  ", n, round(opened, 2), flush=True)
    print(json.dumps(dict(way=way, pause_s=pause, recordings=times, without_sound=silent, failed=failed, slowest_open_s=round(slowest, 2))), flush=True)
    r.close()
    print("closed", flush=True)
    os._exit(0)


if __name__ == "__main__":
    if len(sys.argv) > 1:
        run(sys.argv[1], float(sys.argv[2]), int(sys.argv[3]))
    for way, pause in ((WAYS[0], 0), (WAYS[1], 0), (WAYS[2], 0), (WAYS[2], 0.6), (WAYS[0], 0.05), (WAYS[1], 0.05)):
        print(f"--- {way}, pause {pause} s", flush=True)
        p = subprocess.Popen([sys.executable, "-u", __file__, way, str(pause), "60"])
        try:
            p.wait(100)
        except subprocess.TimeoutExpired:
            print("STUCK", way, pause, flush=True)
            said = subprocess.run(["/usr/bin/sample", str(p.pid), "2", "-mayDie"], capture_output=True, text=True, check=False).stdout
            keep = [line[:170] for line in said.splitlines() if any(w in line for w in ("Thread_", "portaudio", "CoreAudio", "AudioToolbox", "HAL", "pthread", "psynch", "mach_msg", "ulock"))]
            print("\n".join(keep[:130]), flush=True)
            p.kill()
            p.wait()
