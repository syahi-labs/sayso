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
import objc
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
        note(f"= {frame.size.width:.0f}x{frame.size.height:.0f} {'in' if inside else 'out'}")

    def shell_(self, timer):
        BAR.sync(CFG)

    def next_(self, timer):
        script()


WHAT = sys.argv[1]   # "area": the sensor is made once; "pointer": the pointer decides; or "both"
CFG = SimpleNamespace(show=bm.SHOW_ALWAYS, position=bm.EDGE_CENTRE, hide_from_screen_sharing=False)
controller = SimpleNamespace(
    cfg=SimpleNamespace(recording_bar=CFG), engine=SimpleNamespace(session=None),
    set_bar_position=lambda edge: None, handle=lambda act: None)
bm.read_input = lambda c: bm.BarInput(ready=True, hotkey_words="Fn or right Option", can_start=True)
bm.hotkey_remote = lambda c: None

app = AppKit.NSApplication.sharedApplication()
objc.classAddMethods(bar_module._BarView, [objc.selector(
    lambda self, event: exited(self, event), selector=b"mouseExited:", signature=b"v@:@")])
if WHAT == "pointer":
    objc.classAddMethods(bar_module._BarView, [objc.selector(
        lambda self: new_area_every_time(self), selector=b"updateTrackingAreas",
        signature=b"v@:")])
app.setActivationPolicy_(AppKit.NSApplicationActivationPolicyAccessory)
BAR = bar_module.RecordingBar(controller)
PANEL = BAR.panel
hover, move, look = BAR.set_hover, BAR._move, BAR.look_for_pointer


def set_hover(on):
    note(f"macOS says {'over it' if on else 'gone'}")
    hover(on)


def left():
    """What macOS says; the tick calls the other one."""
    note("macOS says gone, " + ("and it is" if not bm.over(BAR._frame, tuple(
        AppKit.NSEvent.mouseLocation())) else "but it is there"))
    if WHAT == "area":
        hover(False)   # only the sensor is made once; every message is believed
    else:
        look()


def new_area_every_time(self):
    if self.area is not None:
        self.removeTrackingArea_(self.area)
    self.area = AppKit.NSTrackingArea.alloc().initWithRect_options_owner_userInfo_(
        self.bounds(), AppKit.NSTrackingMouseEnteredAndExited | AppKit.NSTrackingActiveAlways
        | AppKit.NSTrackingInVisibleRect, self, None)
    self.addTrackingArea_(self.area)
    objc.super(bar_module._BarView, self).updateTrackingAreas()


def exited(self, event):
    left()


def moved(frame, duration):
    note(f"goes to {frame[2]:.0f}x{frame[3]:.0f}")
    move(frame, duration)


def drawn(bounds):
    note(f"draws {BAR.current.shape} at {bounds.size.width:.0f}x{bounds.size.height:.0f}")
    draw(bounds)


draw = BAR.draw
BAR.set_hover, BAR._move, BAR.draw = set_hover, moved, drawn
print("Reduce Motion here:", BAR.reduce_motion())
BAR.reduce_motion = lambda: False   # as on the Mac of most people: the bar grows and shrinks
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
                     ("on the right edge", (x0 + w - 1.5, cy))):
        still = [(at[0], at[1], 1.2)]
        shaking = [(at[0] + i % 2, at[1] - i // 2 % 2, 0.02) for i in range(60)]
        yield f"{name}, still", line(away, at, 8) + still, 2.5
        yield "away again", line(at, away, 8), 1.5
        yield f"{name}, a hand that shakes", line(away, at, 8) + shaking, 3.0
        yield "away again", line(at, away, 8), 1.5
    yield "along it, slowly", line((x0 - 90, cy), (x0 + w + 90, cy), 60), 3.5
    yield "away again", line((x0 + w + 90, cy), away, 8), 1.5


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


def count() -> None:
    """How often the bar changed its size in each scene: once on arriving, once on leaving."""
    scene, sizes = "before", {}
    for _at, what in LOG:
        if what.startswith("## "):
            scene = f"{len(sizes):2d} {what[3:]}"
            sizes[scene] = []
        elif what.startswith("goes to ") and scene in sizes:
            sizes[scene].append(what[8:])
    for scene, went in sizes.items():
        print(f"{scene:42s} {len(went)} {' '.join(went[:8])}")


def report() -> None:
    count()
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
