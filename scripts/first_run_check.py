"""Take a built Sayso.app through its first run on a real desktop, and through its first pastes.

    uv run python packaging/first_run.py dist/Sayso.app

Only for a Mac that nobody is using, such as a build machine: it moves the pointer, clicks, and
opens TextEdit. It clicks through the setup guide as a person does, lets Sayso download its speech
model, waits until Sayso listens and pastes the last dictation into the guide's own Try it box. Then
it opens the Sayso window, presses Caps Lock there, and pastes three times into TextEdit. It ends with
1 and says why when Sayso ends, or when a step does not come.

No other test runs the whole app with a window in front. macOS is stricter from that moment on: a
question for the keyboard layout from a background thread ended Sayso there, at the end of the setup
guide of every new Mac, and 7000 tests had not noticed. Not covered: speech, because such a machine
has no voice to record.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import ApplicationServices as ax
import Quartz
from AppKit import NSEvent

TEXT = "Meeting kal subah gyarah baje hai."
GUIDE, WINDOW_TITLE = "Set Up Sayso", "Sayso"
CAPS_LOCK, SPECIAL = 4, {"volume up": 0, "mute": 7, "play": 16, "brightness up": 2}
STARTED = time.monotonic()
SAID = Path(tempfile.mkdtemp()) / "said.txt"


def note(what: str) -> None:
    print(f"{time.monotonic() - STARTED:6.1f} s  {what}", flush=True)


def stop(why: str) -> None:
    note(why)
    text = SAID.read_text(encoding="utf-8", errors="replace").strip() if SAID.exists() else ""
    if text:
        print("Sayso said:\n" + text[-3000:])
    if app.poll() is None:
        app.kill()
    sys.exit(1)


def wait_for(what: str, look, seconds: float):
    """The first true answer of `look`. Sayso must live all the time."""
    until = time.monotonic() + seconds
    while time.monotonic() < until:
        if app.poll() is not None:
            stop(f"Sayso ended while waiting for {what}: exit code {app.returncode}")
        found = look()
        if found:
            return found
        time.sleep(0.5)
    stop(f"{what} did not come within {seconds:.0f} seconds")


# ---- reading windows and menus, and clicking, through macOS's accessibility -----------------------

def get(element, name: str):
    error, value = ax.AXUIElementCopyAttributeValue(element, name, None)
    return value if error == 0 else None


def inside(element, depth: int = 0):
    yield element
    if depth < 14:
        for child in get(element, "AXChildren") or []:
            yield from inside(child, depth + 1)


def label(element) -> str:
    texts = (get(element, name) for name in ("AXTitle", "AXValue", "AXDescription"))
    return next((" ".join(t.split()) for t in texts if isinstance(t, str) and t.strip()), "")


def all_of(root, role: str) -> list:
    return [e for e in inside(root) if get(e, "AXRole") == role]


def window(title: str):
    return next((w for w in get(sayso, "AXWindows") or [] if get(w, "AXTitle") == title), None)


def click(element) -> None:
    """With the pointer. The first click on a window also brings it in front."""
    _, at = ax.AXValueGetValue(get(element, "AXPosition"), ax.kAXValueCGPointType, None)
    _, size = ax.AXValueGetValue(get(element, "AXSize"), ax.kAXValueCGSizeType, None)
    point = Quartz.CGPoint(at.x + size.width / 2, at.y + size.height / 2)
    for kind in (Quartz.kCGEventMouseMoved, Quartz.kCGEventLeftMouseDown, Quartz.kCGEventLeftMouseUp):
        event = Quartz.CGEventCreateMouseEvent(None, kind, point, Quartz.kCGMouseButtonLeft)
        Quartz.CGEventSetIntegerValueField(event, Quartz.kCGMouseEventClickState, 1)
        Quartz.CGEventPost(Quartz.kCGHIDEventTap, event)
        time.sleep(0.05)


def press_escape() -> None:
    for down in (True, False):
        Quartz.CGEventPost(Quartz.kCGHIDEventTap, Quartz.CGEventCreateKeyboardEvent(None, 53, down))
    time.sleep(0.4)


def press_special(number: int) -> None:
    """A key that the Mac reports as a system event, down and up. Numbers: Apple's ev_keymap.h."""
    make = NSEvent.otherEventWithType_location_modifierFlags_timestamp_windowNumber_context_subtype_data1_data2_
    for state in (0xA00, 0xB00):
        event = make(14, (0, 0), state, 0, 0, None, 8, number << 16 | state, -1)
        Quartz.CGEventPost(Quartz.kCGHIDEventTap, event.CGEvent())
        time.sleep(0.03)


def hold_right_option(seconds: float, meanwhile: int | None = None) -> None:
    for down in (True, False):
        Quartz.CGEventPost(Quartz.kCGHIDEventTap, Quartz.CGEventCreateKeyboardEvent(None, 61, down))
        if down:
            if meanwhile is not None:
                time.sleep(0.03)
                press_special(meanwhile)
            time.sleep(seconds)


def status() -> str:
    """The first line of Sayso's menu. Closing the menu presses Escape, which also ends a dictation."""
    return wait_for("the menu", menu, 10)


def menu(title: str = "") -> str:
    """Open Sayso's menu and choose `title`. Returns the first line of the menu, the status."""
    icon = (get(get(sayso, "AXExtrasMenuBar"), "AXChildren") or [None])[0]
    if icon is None:
        return ""
    ax.AXUIElementPerformAction(icon, "AXPress")
    time.sleep(0.6)
    rows = all_of(icon, "AXMenuItem")
    status = label(rows[0]) if rows else ""
    row = next((r for r in rows if label(r) == title and get(r, "AXEnabled")), None)
    if row is not None:
        ax.AXUIElementPerformAction(row, "AXPress")
        return status
    press_escape()
    return "" if title else status


# ---- the first run -------------------------------------------------------------------------------

def through_the_guide() -> bool:
    """One look at the guide, and one click on its blue button. True on the Try it page once Sayso
    listens."""
    guide = window(GUIDE)
    if guide is None:
        return False
    page = " | ".join(label(e)[:80] for e in all_of(guide, "AXStaticText")[-4:] if label(e))
    if page != through_the_guide.last:
        through_the_guide.last = page
        note(page)
    if try_box(guide) is not None:
        return "Hold " in page
    buttons = {label(b): b for b in all_of(guide, "AXButton") if get(b, "AXEnabled")}
    # Skip where the blue button would leave the guide (Globe key).
    wanted = next((n for n in ("Download", "Skip", "Continue") if n in buttons), None)
    if wanted:
        click(buttons[wanted])
    return False


def try_box(guide):
    return next((e for e in inside(guide) if get(e, "AXDescription") == "Try it box"), None)


def on_the_paper() -> int:
    found = subprocess.run(["pgrep", "-x", "TextEdit"], capture_output=True, text=True).stdout.split()
    if not found:
        return 0
    edit = ax.AXUIElementCreateApplication(int(found[0]))
    return sum(str(get(e, "AXValue") or "").count(TEXT) for e in all_of(edit, "AXTextArea"))


through_the_guide.last = ""
home = Path(tempfile.mkdtemp())
history = home / ".local/share/sayso/history.jsonl"   # a last dictation, for Paste Last Transcript
history.parent.mkdir(parents=True)
history.write_text(json.dumps({"status": "ok", "raw": TEXT, "refined": TEXT}) + "\n", encoding="utf-8")
paper = home / "paper.txt"
paper.write_text("", encoding="utf-8")

with open(SAID, "wb") as said:
    app = subprocess.Popen([*sys.argv[2:], str(Path(sys.argv[1]).resolve() / "Contents/MacOS/Sayso")],
                           env={**os.environ, "HOME": str(home)}, stdout=said, stderr=said)
sayso = ax.AXUIElementCreateApplication(app.pid)
if not ax.AXIsProcessTrusted():
    stop("this program may not click and read windows here (Accessibility)")

wait_for("the Try it page, with Sayso listening", through_the_guide, 400)
click(try_box(window(GUIDE)))
wait_for("Paste Last Transcript in the menu", lambda: menu("Paste Last Transcript"), 20)
wait_for("the text in the Try it box",
         lambda: TEXT in str(get(try_box(window(GUIDE)), "AXValue") or ""), 15)
note("pasted into the Try it box")
wait_for("Settings in the menu", lambda: menu("Settings…"), 20)
click(next(e for e in all_of(wait_for("the Sayso window", lambda: window(WINDOW_TITLE), 20),
                             "AXStaticText")))
time.sleep(1)
press_special(CAPS_LOCK)   # beside the key itself, which says nothing new here
time.sleep(1)
note("pressed Caps Lock with the Sayso window in front")
usual = status()
hold_right_option(0.12)
time.sleep(0.5)
said_now = status()
note(f"right Option, short: {said_now!r}, before it {usual!r}")
if "Listening" not in said_now:
    stop("right Option did not start a dictation, so the next step would show nothing")
wait_for("the end of that dictation", lambda: status() == usual, 20)
wrong = []
for name, number in SPECIAL.items():
    for seconds in (0.12, 0.7):
        hold_right_option(seconds, number)
        time.sleep(0.3)
        said_now = status()
        note(f"right Option for {seconds} s with {name}: {said_now!r}")
        if said_now != usual:
            wrong.append(f"{name}, {seconds} s: {said_now!r}")
            wait_for("the end of that dictation", lambda: status() == usual, 30)
if wrong:
    stop("counted as a dictation: " + "; ".join(wrong))
note("a volume, mute, play or brightness key under right Option is no dictation")
for turn in (1, 2, 3):
    subprocess.run(["open", "-a", "TextEdit", str(paper)], check=True)   # in front again
    time.sleep(3 if turn == 1 else 1.5)
    wait_for("Paste Last Transcript in the menu", lambda: menu("Paste Last Transcript"), 20)
    wait_for(f"paste {turn} in TextEdit", lambda: on_the_paper() == turn, 15)
    note(f"pasted {turn}")
if app.poll() is not None:
    stop(f"Sayso ended after the pastes: exit code {app.returncode}")
app.terminate()
note("first run ok: the guide to its end, the speech model, listening, the keys, and three pastes")
