"""Go through Sayso's first run and its first pastes on a Mac that nobody is using.

It starts the app as somebody would, clicks through the setup guide with the pointer, lets it
download the speech model, waits until Sayso listens, and pastes into TextEdit from the menu. It
says what it sees, and how Sayso ended if it did.

    uv run python scripts/first_run_check.py /Applications/Sayso.app
"""
from __future__ import annotations

import json
import os
import pathlib
import subprocess
import sys
import tempfile
import time

import ApplicationServices as AX
import Quartz

T0 = time.monotonic()
HOME = pathlib.Path(tempfile.mkdtemp())
TEXT = "Meeting kal subah gyarah baje hai."


def note(what: str) -> None:
    print(f"{time.monotonic() - T0:7.1f} {what}", flush=True)


def get(element, name):
    error, value = AX.AXUIElementCopyAttributeValue(element, name, None)
    return value if error == 0 else None


def everything(element, depth=0):
    yield element
    if depth < 14:
        for child in get(element, "AXChildren") or []:
            yield from everything(child, depth + 1)


def label(element) -> str:
    for name in ("AXTitle", "AXValue", "AXDescription"):
        value = get(element, name)
        if isinstance(value, str) and value.strip():
            return " ".join(value.split())
    return ""


def find(root, role: str, *names: str):
    for element in everything(root):
        if get(element, "AXRole") == role and label(element) in names:
            return element
    return None


def click(element) -> None:
    """With the real pointer, as a person does: the first click also brings the window in front."""
    place, size = get(element, "AXPosition"), get(element, "AXSize")
    _, at = AX.AXValueGetValue(place, AX.kAXValueCGPointType, None)
    _, wide = AX.AXValueGetValue(size, AX.kAXValueCGSizeType, None)
    point = Quartz.CGPoint(at.x + wide.width / 2, at.y + wide.height / 2)
    for kind in (Quartz.kCGEventMouseMoved, Quartz.kCGEventLeftMouseDown, Quartz.kCGEventLeftMouseUp):
        event = Quartz.CGEventCreateMouseEvent(None, kind, point, Quartz.kCGMouseButtonLeft)
        Quartz.CGEventSetIntegerValueField(event, Quartz.kCGMouseEventClickState, 1)
        Quartz.CGEventPost(Quartz.kCGHIDEventTap, event)
        time.sleep(0.05)


def front() -> str:
    from AppKit import NSWorkspace

    app = NSWorkspace.sharedWorkspace().frontmostApplication()
    return str(app.localizedName()) if app else "nobody"


def ended(when: str) -> None:
    if app.poll() is not None:
        note(f"SAYSO ENDED {when}: exit code {app.returncode}")
        note(open("said.txt", encoding="utf-8", errors="replace").read()[-1500:])
        sys.exit(1)


def guide():
    for window in get(ui, "AXWindows") or []:
        if get(window, "AXTitle") == "Set Up Sayso":
            return window
    return None


def page(window) -> list[str]:
    return [label(e) for e in everything(window) if get(e, "AXRole") == "AXStaticText" and label(e)]


def menu(title: str) -> bool:
    """Choose `title` in Sayso's menu in the menu bar."""
    bar = get(ui, "AXExtrasMenuBar")
    items = get(bar, "AXChildren") if bar is not None else None
    if not items:
        note("no menu bar icon found")
        return False
    AX.AXUIElementPerformAction(items[0], "AXPress")
    time.sleep(0.6)
    rows = [e for e in everything(items[0]) if get(e, "AXRole") == "AXMenuItem"]
    said = [(label(e), bool(get(e, "AXEnabled"))) for e in rows if label(e)]
    for row in rows:
        if label(row) == title and get(row, "AXEnabled"):
            AX.AXUIElementPerformAction(row, "AXPress")
            return True
    note(f"menu without a usable '{title}': {said[:8]}")
    AX.AXUIElementPerformAction(items[0], "AXCancel")
    return False


history = HOME / ".local/share/sayso/history.jsonl"
history.parent.mkdir(parents=True)
history.write_text(json.dumps({"status": "ok", "raw": TEXT, "refined": TEXT}) + "\n", encoding="utf-8")
note(f"may this program click and read windows: {AX.AXIsProcessTrusted()}")
env = {**os.environ, "HOME": str(HOME), "SSL_CERT_FILE": "/etc/ssl/cert.pem"}
app = subprocess.Popen([sys.argv[1] + "/Contents/MacOS/Sayso"], env=env, stdout=open("said.txt", "w"),
                       stderr=subprocess.STDOUT)
ui = AX.AXUIElementCreateApplication(app.pid)

# The guide, up to the page where the first dictation is tried.
last, since = None, time.monotonic()
while time.monotonic() - T0 < 420:
    time.sleep(1)
    ended("in the setup guide")
    window = guide()
    if window is None:
        if time.monotonic() - T0 > 60:
            note("no guide after a minute")
            break
        continue
    texts = page(window)
    if texts != last:
        last, since = texts, time.monotonic()
        note(f"front: {front()} | " + " | ".join(t[:90] for t in texts[-6:]))
    if any("Hold " in t and "say something" in t.lower() for t in texts) or find(window, "AXButton", "Skip"):
        buttons = [label(e) for e in everything(window) if get(e, "AXRole") == "AXButton" and label(e)]
        note(f"buttons: {buttons}")
    button = find(window, "AXButton", "Continue", "Download", "Skip")
    if button is not None and get(button, "AXEnabled"):
        if "Try it" in " ".join(texts[:3]) and label(button) == "Skip":
            break
        click(button)
    if history.stat().st_size and (HOME / "Library/Application Support/Sayso/models").exists():
        done = [p for p in (HOME / "Library/Application Support/Sayso/models").iterdir()
                if p.suffix == ".bin"]
        if done and time.monotonic() - since > 45:
            break
note("the guide is through, or nothing changes any more")
ended("after the setup guide")

# Into another app, five times, with Sayso's own window in front in between.
paper = HOME / "paper.txt"
paper.write_text("", encoding="utf-8")
subprocess.run(["open", "-a", "TextEdit", str(paper)], check=False)
time.sleep(6)
note(f"front: {front()}")
for turn in range(1, 6):
    subprocess.run(["open", "-a", "TextEdit", str(paper)], check=False)
    time.sleep(1.5)
    chosen = menu("Paste Last Transcript")
    time.sleep(2.5)
    ended(f"at paste {turn}")
    pid = subprocess.run(["pgrep", "-x", "TextEdit"], capture_output=True, text=True).stdout.split()
    text = ""
    if pid:
        edit = AX.AXUIElementCreateApplication(int(pid[0]))
        text = " ".join(str(get(e, "AXValue") or "") for e in everything(edit)
                        if get(e, "AXRole") == "AXTextArea")
    note(f"paste {turn}: chosen {chosen}, front {front()}, times on the paper: {text.count(TEXT)}")
    if turn == 2:
        note(f"Sayso's own window: {menu('Open Sayso')}")
        time.sleep(3)
        ended("with its own window open")
        note(f"front: {front()}")
note("SAYSO LIVES")
app.terminate()
