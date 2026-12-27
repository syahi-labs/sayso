"""A trial for GitHub's Macs: what macOS asks when somebody opens a downloaded Sayso for the first time.

It goes through the steps of docs/install.md as far as the question for the password, writes down the
words and buttons of every window, and then presses Cancel. It types no password anywhere, so it
can't show what comes after a right one.
"""
import subprocess
import sys
import time

import ApplicationServices as ax
import Quartz

APP = "/Applications/Sayso.app"
QUIET = {"Window Server", "Dock", "Finder", "Control Center", "Control Centre", "Notification Center",
         "Notification Centre", "SystemUIServer", "Spotlight", "Terminal", "WindowManager", "Wallpaper",
         "TextInputMenuAgent"}
T0 = time.monotonic()
shots = 0


def note(what):
    print(f"{time.monotonic() - T0:6.1f} s  {what}", flush=True)


def get(element, name):
    error, value = ax.AXUIElementCopyAttributeValue(element, name, None)
    return value if error == 0 else None


def inside(element, depth=0):
    yield element, depth
    if depth < 40:
        for child in get(element, "AXChildren") or []:
            yield from inside(child, depth + 1)


def label(element):
    texts = (get(element, n) for n in ("AXTitle", "AXValue", "AXDescription"))
    return next((" ".join(t.split()) for t in texts if isinstance(t, str) and t.strip()), "")


def on_screen():
    """(program, its number, title) of every window that isn't part of the desktop."""
    found = Quartz.CGWindowListCopyWindowInfo(Quartz.kCGWindowListOptionOnScreenOnly, Quartz.kCGNullWindowID)
    return sorted({(w.get("kCGWindowOwnerName", "?"), int(w["kCGWindowOwnerPID"]), w.get("kCGWindowName") or "")
                   for w in found or [] if w.get("kCGWindowOwnerName", "?") not in QUIET
                   and w["kCGWindowBounds"]["Height"] > 40})


def picture():
    global shots
    shots += 1
    name = f"shots/{shots:02d}.png"
    subprocess.run(["screencapture", "-x", name], check=False)
    words = subprocess.run(["./read_words", name], capture_output=True, text=True, timeout=90)
    lines = [line for line in words.stdout.splitlines() if line.strip()]
    note(f"picture {shots}, the words on it: " + " | ".join(lines)[:1500])


def describe(program, pid):
    root = ax.AXUIElementCreateApplication(pid)
    windows = get(root, "AXWindows") or []
    if not windows:
        note(f"  {program}: its windows can't be read")
    for window in windows:
        for element, depth in inside(window):
            role = get(element, "AXRole")
            if role in ("AXStaticText", "AXButton", "AXTextField", "AXHeading", "AXCheckBox", "AXPopUpButton"):
                more = "" if get(element, "AXEnabled") in (None, True) else ", grey"
                kind = get(element, "AXSubrole") or ""
                print(f"            {role[2:]}{' ' + kind[2:] if kind else ''}{more}: {label(element)!r}"[:260], flush=True)


def button(texts, programs=None):
    for program, pid, _ in on_screen():
        if programs and program not in programs:
            continue
        for window in get(ax.AXUIElementCreateApplication(pid), "AXWindows") or []:
            for element, _ in inside(window):
                if get(element, "AXRole") == "AXButton" and label(element) in texts:
                    return element
    return None


def press(element):
    name = label(element)
    error = ax.AXUIElementPerformAction(element, "AXPress")
    note(f"pressed {name!r}" + (f", error {error}" if error else ""))


def wait(what, look, seconds=45):
    until = time.monotonic() + seconds
    while time.monotonic() < until:
        found = look()
        if found:
            return found
        time.sleep(0.5)
    note(f"{what}: nothing within {seconds} seconds")
    return None


def at_work():
    """Whether macOS still shows its progress window, "Verifying “Sayso”…"."""
    return any(label(element).startswith("Verifying") for program, pid, _ in on_screen() if program == "CoreServicesUIAgent"
               for window in get(ax.AXUIElementCreateApplication(pid), "AXWindows") or []
               for element, _ in inside(window) if get(element, "AXRole") == "AXStaticText")


def changed(before, seconds=45, what="a new window"):
    """The windows that weren't there before, described and photographed, once macOS has verified Sayso."""
    new = wait(what, lambda: [w for w in on_screen() if w not in before], seconds)
    if new:
        started = time.monotonic()
        wait("the end of Verifying", lambda: not at_work(), 120)
        note(f"verified for {time.monotonic() - started:.0f} s more")
        time.sleep(2)
        new = wait(what, lambda: [w for w in on_screen() if w not in before], 20) or []
        for program, pid, title in new:
            note(f"window of {program} ({pid}), title {title!r}")
        for program, pid in sorted({(w[0], w[1]) for w in new}):
            describe(program, pid)
    picture()
    return new


def sayso():
    out = subprocess.run(["ps", "-axo", "pid=,rss=,stat=,command="], capture_output=True, text=True).stdout
    found = [" ".join(line.split()[:3]) for line in out.splitlines() if line.strip().endswith("/Contents/MacOS/Sayso")]
    note(f"Sayso among the running programs (number, KB, state): {found or 'no'}")


def open_it():
    before = on_screen()
    note("open Sayso")
    subprocess.Popen(["open", APP])
    return before


def main():
    note(f"accessibility allowed: {bool(ax.AXIsProcessTrusted())}; windows now: {on_screen()}")
    before = open_it()
    changed(before, 60)
    sayso()
    done = button({"Done", "Cancel", "OK"}, {"CoreServicesUIAgent", "UserNotificationCenter"}) or button({"Done"})
    if done is None:
        note("no Done button: the first question did not come")
        return 1
    press(done)
    time.sleep(2)
    sayso()

    before = on_screen()
    subprocess.run(["open", "x-apple.systempreferences:com.apple.settings.PrivacySecurity.extension"], check=False)
    wait("System Settings", lambda: [w for w in on_screen() if w[0] == "System Settings"])
    time.sleep(6)
    anyway = wait("the button Open Anyway", lambda: button({"Open Anyway"}, {"System Settings"}), 40)
    picture()
    if anyway is None:
        for program, pid, _ in on_screen():
            if program == "System Settings":
                describe(program, pid)
        return 1
    before = on_screen()
    press(anyway)
    changed(before, 45, "the question after the first Open Anyway")
    sayso()

    before = on_screen()
    second = button({"Open Anyway", "Open"}, {w[0] for w in before} - {"System Settings"})
    if second is not None:
        press(second)
        changed(before, 45, "the question for the person")
        sayso()
    else:
        note("no second Open Anyway: the question for the person came first, or none came")

    note("everything on the screen now:")
    for program, pid, title in on_screen():
        note(f"window of {program} ({pid}), title {title!r}")
        describe(program, pid)

    cancel = button({"Cancel", "Don’t Allow"}, {w[0] for w in on_screen()} - {"System Settings"})
    if cancel is not None:
        press(cancel)
    else:
        note("no Cancel button that can be read: Escape instead")
        for down in (True, False):
            Quartz.CGEventPost(Quartz.kCGHIDEventTap, Quartz.CGEventCreateKeyboardEvent(None, 53, down))
    time.sleep(5)
    picture()
    sayso()

    note("a second try to open it, after Cancel")
    before = open_it()
    changed(before, 45)
    sayso()
    return 0


if __name__ == "__main__":
    sys.exit(main())
