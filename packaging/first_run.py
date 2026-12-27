"""Take a built Sayso.app through a person's first minutes with it, on a real desktop.

    uv run python packaging/first_run.py /Applications/Sayso.app

GitHub's Macs run this for every build. Elsewhere it stops at once unless you add --on-this-mac, and
then nobody else may use the Mac: it moves the pointer, clicks, presses keys, opens TextEdit and
lets Sayso listen for a moment.

It goes through the setup guide as a person does and lets Sayso download its speech model. Once
Sayso listens, it pastes the last dictation into the guide's own Try it box, opens the Sayso window
and presses Caps Lock there, holds the shortcut, alone and with volume, mute, play and brightness
keys, pastes three times into TextEdit, holds the shortcut once more, and chooses Quit Sayso. It
ends with 1 and says why when Sayso ends before that, when a step does not come, when only Sayso's
emergency exit ends it, when Sayso printed anything (in a good first run it prints nothing), or when
macOS's log holds an error in its window code or says nothing about Sayso at all. The app does not
see this machine's Python (plain_mac.sb).

No other test runs the whole app with a window in front, and macOS is stricter from that moment on: a
question for the keyboard layout from a background thread ended Sayso there, at the end of the setup
guide of every new Mac, and 7000 tests had not noticed. Not covered: speech, because such a machine
has no voice to record, and the permissions, because it has given them already.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tempfile
import time
import traceback
from pathlib import Path

import ApplicationServices as ax
import Quartz
from AppKit import NSEvent

TEXT = "Meeting kal subah gyarah baje hai."
GUIDE, WINDOW = "Set Up Sayso", "Sayso"
CAPS_LOCK, SPECIAL_KEYS = 4, {"volume up": 0, "mute": 7, "play": 16, "brightness up": 2}
ESCAPE, RIGHT_OPTION = 53, 61
QUIT_BY_FORCE_S = 3.0   # QUIT_FORCE_EXIT_S in sayso/app/engine.py: it ends a Sayso that hangs, with 0 too
# What Sayso may print in a good first run: that macOS switched its key listener off and Sayso
# switched it on again. And lines that macOS itself writes, which begin with a date and the program.
HARMLESS = re.compile(r"macOS disabled the hotkey tap \(.+\); re-enabled it"
                      r"|\d{4}-\d\d-\d\d \d\d:\d\d:\d\d\.\d+ Sayso\[.*")
# When macOS calls a function of Sayso (a timer, a click, the menu about to open) and that one fails,
# macOS catches the error. Nothing is printed. The only trace is in macOS's own log, in one of these
# forms. macOS 15 and 26 write the reason down too, macOS 27 leaves it out. One case leaves no such
# trace: the menu on macOS 15. There it does not open the next time.
WINDOW_ERROR = re.compile(r"OC_PythonException|HIExceptions\] FAULT: |Exception raised in |<class '"
                          r"|AppKit:General\] (?:NS\w+Exception|\*\*\* [-+]\[)")
STARTED = time.monotonic()


def note(what: str) -> None:
    print(f"{time.monotonic() - STARTED:6.1f} s  {what}", flush=True)


def what_sayso_printed() -> list[str]:
    return [line for line in said.read_text(encoding="utf-8", errors="replace").splitlines()
            if line.strip()]


def in_macos_log() -> list[str]:
    """What macOS's own log holds about this Sayso. An entry can have several lines: the menu's
    has the reason of its error in the last one."""
    shown = subprocess.run(["/usr/bin/log", "show", "--last", "30m", "--style", "compact",
                            "--predicate", f"processID == {app.pid}"], capture_output=True, text=True)
    if shown.stderr.strip():
        note(f"macOS's log: {shown.stderr.strip()}")
    entries = re.split(r"\n(?=\d{4}-\d\d-\d\d \d\d:\d\d:\d\d)", shown.stdout)
    return [entry for entry in entries if f"Sayso[{app.pid}:" in entry.split("\n")[0]]


def stop(why: str) -> None:
    note(why)
    if app.poll() is None:
        app.kill()   # before the question to the log, which might fail
    if what_sayso_printed():
        print("Sayso printed:\n" + "\n".join(what_sayso_printed()), flush=True)
    errors = [entry for entry in in_macos_log() if WINDOW_ERROR.search(entry)]
    if errors:
        print("Errors in the window code, from macOS's log:\n" + "\n".join(errors), flush=True)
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


# ---- windows and menus, read and clicked through macOS's accessibility ----------------------------

def get(element, name: str):
    error, value = ax.AXUIElementCopyAttributeValue(element, name, None)
    return value if error == 0 else None


def inside(element, depth: int = 0):
    yield element
    if depth < 14:
        for child in get(element, "AXChildren") or []:
            yield from inside(child, depth + 1)


def all_of(root, role: str) -> list:
    return [e for e in inside(root) if get(e, "AXRole") == role]


def label(element) -> str:
    texts = (get(element, name) for name in ("AXTitle", "AXValue", "AXDescription"))
    return next((" ".join(t.split()) for t in texts if isinstance(t, str) and t.strip()), "")


def window(title: str):
    return next((w for w in get(sayso, "AXWindows") or [] if get(w, "AXTitle") == title), None)


def try_box(guide):
    return next((e for e in inside(guide) if get(e, "AXDescription") == "Try it box"), None)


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


def press(key: int, seconds: float = 0, meanwhile: int | None = None) -> None:
    """Hold `key` for `seconds`. `meanwhile`: a special key right after it goes down."""
    Quartz.CGEventPost(Quartz.kCGHIDEventTap, Quartz.CGEventCreateKeyboardEvent(None, key, True))
    if meanwhile is not None:
        time.sleep(0.03)
        press_special(meanwhile)
    time.sleep(seconds)
    Quartz.CGEventPost(Quartz.kCGHIDEventTap, Quartz.CGEventCreateKeyboardEvent(None, key, False))


def press_special(number: int) -> None:
    """A key that the Mac reports as a system event, down and up. Numbers: Apple's ev_keymap.h."""
    make = NSEvent.otherEventWithType_location_modifierFlags_timestamp_windowNumber_context_subtype_data1_data2_
    for state in (0xA00, 0xB00):
        event = make(14, (0, 0), state, 0, 0, None, 8, number << 16 | state, -1)
        Quartz.CGEventPost(Quartz.kCGHIDEventTap, event.CGEvent())
        time.sleep(0.03)


def menu(choose: str = "") -> str:
    """Open Sayso's menu and choose a row. The answer is the menu's first line, which says what Sayso
    is doing, or "" when that row cannot be chosen now. Without a row, Escape closes the menu, and
    that also ends a dictation."""
    icon = (get(get(sayso, "AXExtrasMenuBar"), "AXChildren") or [None])[0]
    if icon is None:
        return ""
    ax.AXUIElementPerformAction(icon, "AXPress")
    time.sleep(0.6)
    rows = all_of(icon, "AXMenuItem")
    first = label(rows[0]) if rows else ""
    row = next((r for r in rows if choose and label(r) == choose and get(r, "AXEnabled")), None)
    if row is not None:
        menu.chosen = time.monotonic()
        ax.AXUIElementPerformAction(row, "AXPress")
        return first
    press(ESCAPE)
    time.sleep(0.4)
    return "" if choose else first


def status() -> str:
    return wait_for("the menu", menu, 10)


def paste_last(where: str, came) -> None:
    wait_for("Paste Last Transcript in the menu", lambda: menu("Paste Last Transcript"), 20)
    wait_for(f"the text in {where}", came, 15)
    note(f"pasted into {where}")


# ---- the first run -------------------------------------------------------------------------------

def through_the_guide() -> bool:
    """One look at the guide, and one click on. True on the Try it page once Sayso listens."""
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
    if "Try Again" in buttons:
        # A connection that drops is no fault of Sayso, and the download goes on from there. A
        # damaged file or a certificate that is not right may be gone at the second try, too, but
        # people would meet it.
        whole = " ".join(label(e) for e in all_of(guide, "AXStaticText"))
        if "connection dropped" not in whole and "could not send" not in whole:
            stop(f"Try Again came for another reason than the connection: {page}")
        through_the_guide.again += 1
        if through_the_guide.again > 3:
            stop(f"the download stopped a fourth time: {page}")
        time.sleep(10)
        click(buttons["Try Again"])
        return False
    # Skip comes before Continue: on the Globe key page, Continue would open System Settings.
    wanted = next((n for n in ("Download", "Skip", "Continue") if n in buttons), None)
    if wanted:
        click(buttons[wanted])
    return False


def in_front(title: str) -> bool:
    """Whether Sayso is the app in front, and this its window with the keyboard."""
    return bool(get(sayso, "AXFrontmost")) and window(title) is not None \
        and get(get(sayso, "AXFocusedWindow"), "AXTitle") == title


def listens(when: str, usual: str) -> None:
    """Right Option alone starts a dictation. Opening the menu shows it, and closing it ends it."""
    press(RIGHT_OPTION, 0.12)
    time.sleep(0.5)
    now = status()
    note(f"right Option, short, {when}: {now!r}, before it {usual!r}")
    if "Listening" not in now:
        stop(f"right Option {when} did not start a dictation")
    wait_for("the end of that dictation", lambda: status() == usual, 20)


def on_the_paper() -> int:
    """How often the text stands in TextEdit."""
    found = subprocess.run(["pgrep", "-x", "TextEdit"], capture_output=True, text=True).stdout.split()
    if not found:
        return 0
    edit = ax.AXUIElementCreateApplication(int(found[0]))
    return sum(str(get(e, "AXValue") or "").count(TEXT) for e in all_of(edit, "AXTextArea"))


def main() -> None:
    wait_for("the Try it page, with Sayso listening", through_the_guide, 400)
    settings = home / ".config/sayso/config.toml"
    if "\nhistory_days = 90\n" not in (settings.read_text("utf-8") if settings.exists() else ""):
        stop("the first launch did not write the starter settings, which keep the history 90 days")

    # A machine has nothing to say, so the last dictation is written down for it.
    history = home / ".local/share/sayso/history.jsonl"
    history.parent.mkdir(parents=True, exist_ok=True)
    history.write_text(json.dumps({"status": "ok", "raw": TEXT, "refined": TEXT}) + "\n", "utf-8")
    click(try_box(window(GUIDE)))
    paste_last("the Try it box", lambda: TEXT in str(get(try_box(window(GUIDE)), "AXValue") or ""))

    wait_for("Settings in the menu", lambda: menu("Settings…"), 20)
    click(all_of(wait_for("the Sayso window", lambda: window(WINDOW), 20), "AXStaticText")[0])
    wait_for("the Sayso window in front", lambda: in_front(WINDOW), 10)
    press_special(CAPS_LOCK)
    time.sleep(1)
    note("pressed Caps Lock with the Sayso window in front")

    usual = status()
    listens("before the special keys", usual)   # else the next step would show nothing
    for name, number in SPECIAL_KEYS.items():
        for seconds in (0.12, 0.7):
            press(RIGHT_OPTION, seconds, number)
            time.sleep(0.3)
            now = status()
            if now != usual:
                stop(f"right Option for {seconds} s with {name} counted as a dictation: {now!r}")
    note("a volume, mute, play or brightness key under right Option is no dictation")
    listens("after the special keys", usual)    # else a shortcut that died there would look fine

    paper = home / "paper.txt"
    paper.write_text("", encoding="utf-8")
    for turn in (1, 2, 3):
        subprocess.run(["open", "-a", "TextEdit", str(paper)], check=True)   # in front again
        time.sleep(3 if turn == 1 else 1.5)
        paste_last(f"TextEdit, {turn} of 3", lambda: on_the_paper() == turn)
    listens("after the pastes", status())

    wait_for("Quit Sayso in the menu", lambda: menu("Quit Sayso"), 20)
    try:
        code = app.wait(20)
    except subprocess.TimeoutExpired:
        stop("Quit Sayso did not end it within 20 seconds")
    took = time.monotonic() - menu.chosen
    if code != 0:
        stop(f"Quit Sayso ended it with exit code {code}")
    if took >= QUIT_BY_FORCE_S:
        stop(f"Sayso did not end by itself after Quit Sayso, its emergency exit did, after {took:.1f} s")
    note(f"Quit Sayso ended it in {took:.1f} s")
    if any(WINDOW_ERROR.search(line) or not HARMLESS.fullmatch(line) for line in what_sayso_printed()):
        stop("Sayso printed what it does not print in a good first run")
    for line in what_sayso_printed():
        note(f"printed, and harmless: {line}")
    log = in_macos_log()
    if not log:
        stop("macOS's log says nothing about Sayso, so an error in the window code would go unseen")
    if any(WINDOW_ERROR.search(entry) for entry in log):
        stop("a function that macOS called went wrong, and macOS caught the error")
    note(f"no error of the window code in the {len(log)} entries of macOS's log")
    note("first run ok")


menu.chosen = 0.0   # when the last row was chosen
through_the_guide.last, through_the_guide.again = "", 0
if __name__ == "__main__":
    if os.environ.get("GITHUB_ACTIONS") != "true" and "--on-this-mac" not in sys.argv:
        sys.exit("This moves the pointer, presses keys and lets Sayso listen. It is meant for GitHub's "
                 "Macs. On one of your own, add --on-this-mac and leave the Mac alone until it ends.")
    home = Path(tempfile.mkdtemp())   # Sayso's home folder, new and empty
    said = home / "said.txt"
    with open(said, "wb") as out:
        app = subprocess.Popen(["sandbox-exec", "-f", str(Path(__file__).with_name("plain_mac.sb")),
                                str(Path(sys.argv[1]).resolve() / "Contents/MacOS/Sayso")],
                               env={**os.environ, "HOME": str(home)}, stdout=out, stderr=out)
    sayso = ax.AXUIElementCreateApplication(app.pid)
    if not ax.AXIsProcessTrusted():
        stop("this program may not click and read windows here (Accessibility)")
    try:
        main()
    except Exception:  # noqa: BLE001 - what Sayso printed belongs beside it, and Sayso has to end
        traceback.print_exc()
        stop("the check itself went wrong, see above")
