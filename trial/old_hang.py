"""A trial, not for main: does a microphone's stop hang when macOS has just told of an overload? Many short recordings under load, the stream closed on a thread as Sayso does. WAY is the recorder of main or of this change."""
import json
import os
import subprocess
import sys
import threading
import time

sys.path.insert(0, "trial")


def run(way, seconds):
    from mic_trial import WAYS, busy, held

    stop = threading.Event()
    for load in (busy, held(30, 0.05), held(60, 0.2)):
        threading.Thread(target=load, args=(stop,), daemon=True).start()
    began, n, silent, longest = time.monotonic(), 0, 0, 0.0
    while time.monotonic() - began < seconds:
        heard = threading.Event()
        s = WAYS[way](lambda *a, heard=heard: heard.set())
        s.start()
        silent += not heard.wait(3)
        time.sleep(0.1 + 0.013 * (n % 11))
        t = threading.Thread(target=lambda s=s: (s.stop(), s.close()), daemon=True)
        t0 = time.monotonic()
        t.start()
        t.join(20)
        if t.is_alive():
            print("HANGS", json.dumps(dict(way=way, recording=n, after_s=round(time.monotonic() - began))), flush=True)
            said = subprocess.run(["/usr/bin/sample", str(os.getpid()), "2", "-mayDie"], capture_output=True, text=True, check=False).stdout
            print("\n".join(line[:170] for line in said.splitlines() if any(w in line for w in ("Thread_", "portaudio", "HAL", "AUHAL", "mutexwait", "AudioUnit")))[:12000], flush=True)
            os._exit(1)
        longest = max(longest, time.monotonic() - t0)
        n += 1
    print(json.dumps(dict(way=way, recordings=n, without_sound=silent, longest_stop_s=round(longest, 2))), flush=True)
    os._exit(0)


if __name__ == "__main__":
    if len(sys.argv) > 1:
        run(sys.argv[1], float(sys.argv[2]))
    for turn in range(2):
        for way in ("as in main", "fetched"):
            subprocess.run([sys.executable, "-u", __file__, way, "240"], check=False)
    print("over", flush=True)
