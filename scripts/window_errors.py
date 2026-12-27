"""A trial: which errors in functions that macOS calls reach the error output, and what does macOS's log say about each?
The program (`app`) has an icon in the menu bar with a menu, and a small window with a button and a drawing. One after the other
five functions of it fail: a timer, a function for later, the menu's own function, a drawing, a click. The driver opens the menu,
clicks, and then prints everything macOS's log holds about the program that sounds like an error."""
import subprocess
import sys
import time

if sys.argv[1:] == ["app"]:
    import objc
    from AppKit import (NSApplication, NSApplicationActivationPolicyAccessory, NSBackingStoreBuffered, NSButton, NSMakeRect, NSMenuItem, NSObject, NSStatusBar, NSMenu, NSView, NSWindow)
    from Foundation import NSTimer
    from PyObjCTools import AppHelper

    def say(text):
        print(f"{time.strftime('%H:%M:%S')} app: {text}", flush=True)

    class Picture(NSView):
        broken = False

        def drawRect_(self, rect):
            if Picture.broken:
                Picture.broken = False
                say("the drawing fails now")
                raise ValueError("planted in a drawing")

    class Delegate(NSObject):
        opened = 0

        def tickOnce_(self, timer):
            say("the timer fails now")
            raise ValueError("planted in a timer")

        def menuNeedsUpdate_(self, menu):
            menu.removeAllItems()
            menu.addItem_(NSMenuItem.alloc().initWithTitle_action_keyEquivalent_("Ready", None, ""))
            Delegate.opened += 1
            say(f"the menu is built, time {Delegate.opened}")
            if Delegate.opened == 2:
                say("the menu's function fails now")
                raise ValueError("planted in the menu's function")

        def draw_(self, timer):
            Picture.broken = True
            picture.setNeedsDisplay_(True)

        @objc.IBAction
        def pressed_(self, sender):
            say("the click fails now")
            raise ValueError("planted in a click")

    app = NSApplication.sharedApplication()
    app.setActivationPolicy_(NSApplicationActivationPolicyAccessory)
    delegate = Delegate.alloc().init()
    item = NSStatusBar.systemStatusBar().statusItemWithLength_(40)
    item.button().setTitle_("T")
    menu = NSMenu.alloc().init()
    menu.setDelegate_(delegate)
    item.setMenu_(menu)
    window = NSWindow.alloc().initWithContentRect_styleMask_backing_defer_(NSMakeRect(300, 300, 300, 200), 3, NSBackingStoreBuffered, False)
    window.setTitle_("Trial")
    picture = Picture.alloc().initWithFrame_(NSMakeRect(0, 100, 300, 100))
    window.contentView().addSubview_(picture)
    button = NSButton.alloc().initWithFrame_(NSMakeRect(20, 20, 120, 32))
    button.setTitle_("Press")
    button.setTarget_(delegate)
    button.setAction_("pressed:")
    window.contentView().addSubview_(button)
    window.makeKeyAndOrderFront_(None)
    app.activateIgnoringOtherApps_(True)

    def for_later():
        say("the function for later fails now")
        raise ValueError("planted in callAfter")

    NSTimer.scheduledTimerWithTimeInterval_target_selector_userInfo_repeats_(3, delegate, "tickOnce:", None, False)
    AppHelper.callLater(6, lambda: AppHelper.callAfter(for_later))
    NSTimer.scheduledTimerWithTimeInterval_target_selector_userInfo_repeats_(24, delegate, "draw:", None, False)
    AppHelper.callLater(45, AppHelper.stopEventLoop)
    say("runs")
    AppHelper.runEventLoop(installInterrupt=False)
    say("ended well")
    raise SystemExit

import ApplicationServices as ax   # noqa: E402
import Quartz  # noqa: E402

child = subprocess.Popen([sys.executable, __file__, "app"])
program = ax.AXUIElementCreateApplication(child.pid)


def get(element, name):
    error, value = ax.AXUIElementCopyAttributeValue(element, name, None)
    return value if error == 0 else None


def say(text):
    print(f"{time.strftime('%H:%M:%S')} driver: {text}", flush=True)


def open_menu():
    icon = (get(get(program, "AXExtrasMenuBar"), "AXChildren") or [None])[0]
    answer = ax.AXUIElementPerformAction(icon, "AXPress") if icon is not None else "no icon"
    time.sleep(1)
    rows = [get(r, "AXTitle") for m in (get(icon, "AXChildren") or []) for r in (get(m, "AXChildren") or [])] if icon is not None else []
    say(f"menu opened, answer {answer}, rows {rows}")
    for down in (True, False):
        Quartz.CGEventPost(Quartz.kCGHIDEventTap, Quartz.CGEventCreateKeyboardEvent(None, 53, down))
    time.sleep(1)


def inside(element):
    yield element
    for c in get(element, "AXChildren") or []:
        yield from inside(c)


time.sleep(10)
for _ in range(3):
    open_menu()
time.sleep(max(0, 10))
for w in get(program, "AXWindows") or []:
    for e in inside(w):
        if get(e, "AXRole") == "AXButton" and get(e, "AXTitle") == "Press":
            _, at = ax.AXValueGetValue(get(e, "AXPosition"), ax.kAXValueCGPointType, None)
            _, size = ax.AXValueGetValue(get(e, "AXSize"), ax.kAXValueCGSizeType, None)
            point = Quartz.CGPoint(at.x + size.width / 2, at.y + size.height / 2)
            for turn in (1, 2):   # the first click brings the window in front
                for kind in (Quartz.kCGEventMouseMoved, Quartz.kCGEventLeftMouseDown, Quartz.kCGEventLeftMouseUp):
                    Quartz.CGEventPost(Quartz.kCGHIDEventTap, Quartz.CGEventCreateMouseEvent(None, kind, point, Quartz.kCGMouseButtonLeft))
                    time.sleep(0.05)
                say(f"clicked, {turn}")
                time.sleep(1.5)
child.wait(60)
say(f"the program ended with {child.returncode}")
out = subprocess.run(["/usr/bin/log", "show", "--last", "3m", "--style", "compact", "--info", "--debug", "--predicate", f"processID == {child.pid}"], capture_output=True, text=True).stdout
lines = [line for line in out.splitlines() if f"[{child.pid}:" in line]
say(f"{len(lines)} lines in macOS's log")
for line in lines:
    if any(w in line for w in ("xception", "Python", "planted", " E  ", " F  ")) and "TCC" not in line:
        print("LOG", line[:260])
