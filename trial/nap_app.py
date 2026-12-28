"""A trial, not for main: an app without a window. How late does a thread wake that wants to wait 10 ms, as Sayso's fetching thread does, while macOS lets the app nap, and while the app says that it is recording?"""
import os
import subprocess
import threading
import time

import AppKit
import Foundation
from PyObjCTools import AppHelper

WORDS = ("nap", "suppress", "latency", "role")


def state():
    said = subprocess.run(["sudo", "-n", "taskinfo", str(os.getpid())], capture_output=True, text=True, check=False).stdout
    return "; ".join(" ".join(line.split()) for line in said.splitlines() if any(w in line.lower() for w in WORDS))[:300]


def waits(seconds, name):
    nothing, late, end = threading.Event(), [], time.monotonic() + seconds
    while time.monotonic() < end:
        began = time.monotonic()
        nothing.wait(0.01)
        late.append(1000 * (time.monotonic() - began))
    late.sort()
    print(f"{name:32} {len(late):6} waits, middle {late[len(late) // 2]:6.1f} ms, one in a hundred over {late[int(len(late) * .99)]:7.1f}, longest {late[-1]:7.1f}", flush=True)


def run():
    process = Foundation.NSProcessInfo.processInfo()
    for n in range(8):
        waits(15, f"no window, {15 * n} to {15 * n + 15} s")
    print("  ", state(), flush=True)
    for _ in range(2):
        said = process.beginActivityWithOptions_reason_(
            Foundation.NSActivityUserInitiatedAllowingIdleSystemSleep | Foundation.NSActivityLatencyCritical, "Recording")
        waits(1, "it says it records, first second")
        waits(15, "it says it records")
        print("  ", state(), flush=True)
        process.endActivity_(said)
        waits(30, "that is over")
    print("over", flush=True)
    os._exit(0)


app = AppKit.NSApplication.sharedApplication()
app.setActivationPolicy_(AppKit.NSApplicationActivationPolicyAccessory)
threading.Thread(target=run, daemon=True).start()
AppHelper.runEventLoop()
