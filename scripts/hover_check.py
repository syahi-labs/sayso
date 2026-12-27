"""Move the pointer over the small bar on a real desktop and write down what the bar does.

For a Mac that nobody is using: it shows the bar and moves the pointer. Usage:

    uv run python scripts/hover_check.py
"""
from __future__ import annotations

import subprocess
import sys
import time
from types import SimpleNamespace

import AppKit
import Quartz
from Foundation import NSObject, NSRunLoop, NSRunLoopCommonModes, NSTimer

from sayso.app import bar as bar_module
from sayso.app import bar_model as bm

T0 = time.monotonic()
LOG: list[tuple[float, str]] = []


def note(what: str) -> None:
    LOG.append((time.monotonic() - T0, what))


# The hand: its own process, as a real pointer is not driven by the app it is over.
HAND = r"""
import sys, time, Quartz
for line in sys.stdin:
    x, y, wait = map(float, line.split())
    p = Quartz.CGPoint(x, y)
    Quartz.CGWarpMouseCursorPosition(p)
    Quartz.CGEventPost(Quartz.kCGHIDEventTap, Quartz.CGEventCreateMouseEvent(
        None, Quartz.kCGEventMouseMoved, p, 0))
    time.sleep(wait)
"""


class Runner(NSObject):
    def look_(self, timer):
        frame = PANEL.frame()
        at = AppKit.NSEvent.mouseLocation()
        inside = AppKit.NSPointInRect(at, frame)
        note(f"= {frame.size.width:.0f}x{frame.size.height:.0f} {'in' if inside else 'out'} "
             f"{picture()}")

    def shell_(self, timer):
        BAR.sync(CFG)

    def next_(self, timer):
        script()


def picture() -> str:
    """What is on the screen of the bar's own window: how wide it is and how much of it is bright."""
    image = Quartz.CGWindowListCreateImage(
        Quartz.CGRectNull, Quartz.kCGWindowListOptionIncludingWindow, PANEL.windowNumber(),
        Quartz.kCGWindowImageBoundsIgnoreFraming | Quartz.kCGWindowImageNominalResolution)
    if image is None:
        return "no picture"
    w, h, row = (Quartz.CGImageGetWidth(image), Quartz.CGImageGetHeight(image),
                 Quartz.CGImageGetBytesPerRow(image))
    data = bytes(Quartz.CGDataProviderCopyData(Quartz.CGImageGetDataProvider(image)))
    middle = data[(h // 2) * row:(h // 2) * row + 4 * w]
    solid = sum(1 for i in range(0, len(middle), 4) if middle[i + 3] > 120)
    bright = sum(1 for y in range(h) for i in range(y * row, y * row + 4 * w, 4)
                 if data[i + 3] > 200 and data[i] > 140)
    return f"solid {solid} of {w}x{h} bright {bright}"


CFG = SimpleNamespace(show=bm.SHOW_ALWAYS, position=bm.EDGE_CENTRE, hide_from_screen_sharing=False)
controller = SimpleNamespace(
    cfg=SimpleNamespace(recording_bar=CFG), engine=SimpleNamespace(session=None),
    set_bar_position=lambda edge: None, handle=lambda act: None)
bm.read_input = lambda c: bm.BarInput(ready=True, hotkey_words="Fn or right Option", can_start=True)
bm.hotkey_remote = lambda c: None

app = AppKit.NSApplication.sharedApplication()
app.setActivationPolicy_(AppKit.NSApplicationActivationPolicyAccessory)
BAR = bar_module.RecordingBar(controller)
PANEL = BAR.panel
hover, move = BAR.set_hover, BAR._move


def set_hover(on):
    note(f"macOS says {'over it' if on else 'gone'}")
    hover(on)


def moved(frame, duration):
    note(f"goes to {frame[2]:.0f}x{frame[3]:.0f}")
    move(frame, duration)


BAR.set_hover, BAR._move = set_hover, moved
hand = subprocess.Popen([sys.executable, "-c", HAND], stdin=subprocess.PIPE, text=True)
runner = Runner.alloc().init()
HEIGHT = AppKit.NSScreen.screens()[0].frame().size.height


def go(points):
    """Points from the bottom left, as AppKit counts; the hand counts from the top."""
    for x, y, wait in points:
        hand.stdin.write(f"{x} {HEIGHT - y} {wait}\n")
    hand.stdin.flush()


def line(a, b, steps=20, wait=0.016):
    return [(a[0] + (b[0] - a[0]) * i / steps, a[1] + (b[1] - a[1]) * i / steps, wait)
            for i in range(1, steps + 1)]


def scenes():
    f = PANEL.frame()
    x0, y0, w, h = f.origin.x, f.origin.y, f.size.width, f.size.height
    cx, cy, away = x0 + w / 2, y0 + h / 2, (x0 + w / 2 + 40, y0 + 260)
    note(f"screen {HEIGHT:.0f} high, the small bar at {x0:.0f},{y0:.0f} is {w:.0f}x{h:.0f}")
    for name, at in (("on the middle", (cx, cy)), ("on the top row", (cx, y0 + h - 1.5)),
                     ("on the bottom row", (cx, y0 + 0.5)), ("on the left edge", (x0 + 0.5, cy)),
                     ("on the right edge", (x0 + w - 1.5, cy))):
        yield name, line(away, at) + [(at[0], at[1], 1.6)], 2.6
        yield "away again", line(at, away), 1.2
    yield "along it, slowly", line((x0 - 90, cy), (x0 + w + 90, cy), 120), 3.0
    yield "away again", line((x0 + w + 90, cy), away), 1.2


STEPS = None


def script():
    global STEPS
    if STEPS is None:
        STEPS = scenes()
    try:
        name, points, seconds = next(STEPS)
    except StopIteration:
        report()
        app.terminate_(None)
        return
    note(f"## {name}")
    go(points)
    NSTimer.scheduledTimerWithTimeInterval_target_selector_userInfo_repeats_(
        seconds, runner, "next:", None, False)


def report() -> None:
    last = None
    for at, what in LOG:
        if what == last:
            continue   # nothing changed since the last look
        last = what
        print(f"{at * 1000:8.0f} {what}")
    sys.stdout.flush()


BAR.start()
for seconds, what in ((1 / 60, "look:"), (0.2, "shell:")):
    timer = NSTimer.timerWithTimeInterval_target_selector_userInfo_repeats_(
        seconds, runner, what, None, True)
    NSRunLoop.currentRunLoop().addTimer_forMode_(timer, NSRunLoopCommonModes)
NSTimer.scheduledTimerWithTimeInterval_target_selector_userInfo_repeats_(
    1.5, runner, "next:", None, False)
app.run()
