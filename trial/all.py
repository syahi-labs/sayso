"""A trial, not for main: every part in a program of its own with a time limit. Says where a part hangs."""
import collections
import subprocess
import sys
import time


def run(*args, limit=100, quiet=False, program="trial/mic_trial.py"):
    p = subprocess.Popen([sys.executable, "-u", program, *args], stdout=subprocess.PIPE if quiet else None, text=True)
    try:
        said = p.communicate(timeout=limit)[0]
        return (said or "").strip() or f"code {p.returncode}"
    except subprocess.TimeoutExpired:
        print("STUCK", *args, flush=True)
        text = subprocess.run(["/usr/bin/sample", str(p.pid), "2", "-mayDie"], capture_output=True, text=True, check=False).stdout
        print("\n".join(line[:170] for line in text.splitlines() if any(w in line for w in ("Thread_", "portaudio", "HAL", "mutexwait", "AudioUnit")))[:9000], flush=True)
        p.kill()
        p.wait()
        return "STUCK"


began = time.monotonic()
PART = sys.argv[1]
run("about", limit=30)
if PART == "ends":
    for load in ("quiet", "python busy", "held 30 ms, 4 times a second", "held 300 ms every second"):
        for _ in range(2):
            run("take", load, limit=150)
        run("ends", load, "80", limit=290)
    print("over after", round(time.monotonic() - began), "s", flush=True)
    sys.exit()
run("many", limit=120)
for way in ("as now", "as in main"):
    print("fresh programs,", way, dict(collections.Counter(run("fresh", way, limit=25, quiet=True) for _ in range(80))), flush=True)
for way in ("thread of our own", "as in main"):
    for pause in ("0", "0.05"):
        run(way, pause, "60", limit=110, program="trial/overlap.py")
print("over after", round(time.monotonic() - began), "s", flush=True)
for way in ("as in main", "fetched"):       # does a stop hang when macOS has just told of an overload?
    run(way, "240", limit=300, program="trial/old_hang.py")
print("all over after", round(time.monotonic() - began), "s", flush=True)
