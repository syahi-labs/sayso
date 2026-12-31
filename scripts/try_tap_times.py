"""How long a tap of 0.12 s lasts on this machine for a program that listens to the keyboard as
Sayso does. For the branch trial/restart-sayso only: Sayso takes a key that is down for 0.3 s as
held, and then it stops when the key comes up."""
from __future__ import annotations

import os
import subprocess
import sys
import time

import Quartz
from pynput import keyboard

RIGHT_OPTION = 61
seen: list[tuple[str, float]] = []


def post(down: bool) -> None:
    Quartz.CGEventPost(Quartz.kCGHIDEventTap,
                       Quartz.CGEventCreateKeyboardEvent(None, RIGHT_OPTION, down))


def taps(name: str, count: int, programs: int) -> None:
    busy = [subprocess.Popen(["/usr/bin/yes"], stdout=subprocess.DEVNULL) for _ in range(programs)]
    posted, heard, lost = [], [], 0
    for number in range(count):
        seen.clear()
        down = time.monotonic()
        post(True)
        time.sleep(0.12)
        up = time.monotonic()
        post(False)
        while time.monotonic() < up + 1 and not any(kind == "up" for kind, _ in seen):
            time.sleep(0.005)
        times = dict(seen)
        if "down" not in times or "up" not in times:
            lost += 1
            print(f"{name}, tap {number}: heard only {[kind for kind, _ in seen]}", flush=True)
            continue
        posted.append(up - down)
        heard.append(times["up"] - times["down"])
        if heard[-1] >= 0.25:
            print(f"{name}, tap {number}: posted {posted[-1]:.3f} s, heard {heard[-1]:.3f} s, the "
                  f"key going down came {times['down'] - down:.3f} s late, coming up "
                  f"{times['up'] - up:.3f} s", flush=True)
        time.sleep(0.05)
    for program in busy:
        program.kill()
    for what, values in (("posted", posted), ("heard", heard)):
        values = sorted(values)
        at = [f"{share:.3%} {values[min(len(values) - 1, int(share * len(values)))]:.3f}"
              for share in (0.5, 0.9, 0.99, 0.999, 1)]
        print(f"{name}, {what}: {len(values)} taps, {', '.join(at)}, 0.3 s or more: "
              f"{sum(v >= 0.3 for v in values)}, lost {lost}", flush=True)


if __name__ == "__main__":
    if os.environ.get("GITHUB_ACTIONS") != "true":
        sys.exit("This presses keys. It is meant for GitHub's Macs only.")
    listener = keyboard.Listener(on_press=lambda key: seen.append(("down", time.monotonic())),
                                 on_release=lambda key: seen.append(("up", time.monotonic())))
    listener.start()
    listener.wait()
    time.sleep(1)
    taps("quiet", 1500, 0)
    taps("busy", 900, 16)
