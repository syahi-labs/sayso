"""The AppKit shell: the only module of the app that imports AppKit.

Rules it keeps:
* AppKit objects are made and touched on the main thread only. Work that blocks (the engine, the
  model download, the setup check) runs on other threads and comes back with `on_main`.
* It decides nothing. Menu clicks go to `AppController.handle`; the guide draws `Guide.rows()`.
* Construction is separate from showing. `build_for_selftest` makes every object (menu, guide
  window, report window, icons) and shows none of them, so a build can be checked on a machine with
  nobody at the keyboard and no permission prompt."""
from __future__ import annotations

import signal
import sys
import webbrowser
from pathlib import Path
from typing import Callable

import objc
from AppKit import (NSAboutPanelOptionApplicationName, NSAboutPanelOptionApplicationVersion,
                    NSAboutPanelOptionCredits, NSAboutPanelOptionVersion, NSAlert,
                    NSAlertFirstButtonReturn, NSApplication,
                    NSApplicationActivationPolicyAccessory, NSBackingStoreBuffered, NSBezierPath,
                    NSBitmapImageRep, NSButton, NSColor, NSFont, NSGraphicsContext, NSImage, NSMakeRect,
                    NSMenu, NSMenuItem, NSPasteboard, NSPasteboardTypeString, NSProgressIndicator,
                    NSScrollView, NSStackView, NSStatusBar, NSTextField, NSTextView, NSTimer,
                    NSVariableStatusItemLength, NSWindow, NSWindowStyleMaskClosable,
                    NSWindowStyleMaskTitled, NSWorkspace)
from Foundation import NSAttributedString, NSObject, NSRunLoop, NSRunLoopCommonModes, NSURL
from PyObjCTools import AppHelper

from . import guide as guide_mod, icons, menu_model as mm, report
from .controller import MIC_IN_USE, AppController
from .state import ICON_STATES

ICON_SIZE = 18
ICON_SCALE = 2
TICK_SECONDS = 0.2
GUIDE_POLL_EVERY = 5          # ticks, so about once a second
WINDOW_WIDTH = 560
TEXT_WIDTH = WINDOW_WIDTH - 60


# ---- the icon -------------------------------------------------------------------------------

def draw_icon(state: str) -> "NSImage":
    """A template image for one icon state."""
    px = ICON_SIZE * ICON_SCALE
    rep = NSBitmapImageRep.alloc().initWithBitmapDataPlanes_pixelsWide_pixelsHigh_bitsPerSample_samplesPerPixel_hasAlpha_isPlanar_colorSpaceName_bytesPerRow_bitsPerPixel_(
        None, px, px, 8, 4, True, False, "NSCalibratedRGBColorSpace", 0, 0)
    rep.setSize_((ICON_SIZE, ICON_SIZE))
    NSGraphicsContext.saveGraphicsState()
    NSGraphicsContext.setCurrentContext_(NSGraphicsContext.graphicsContextWithBitmapImageRep_(rep))
    try:
        NSColor.blackColor().set()
        for kind, params, filled in icons.SHAPES[state]:
            if kind == "rrect":
                x, y, w, h, r = params
                path = NSBezierPath.bezierPathWithRoundedRect_xRadius_yRadius_(NSMakeRect(x, y, w, h), r, r)
            elif kind == "arc":
                cx, cy, r, start, end = params
                path = NSBezierPath.bezierPath()
                path.appendBezierPathWithArcWithCenter_radius_startAngle_endAngle_(
                    (cx, cy), r, start, end)
            elif kind == "line":
                x1, y1, x2, y2 = params
                path = NSBezierPath.bezierPath()
                path.moveToPoint_((x1, y1))
                path.lineToPoint_((x2, y2))
            else:   # dot
                cx, cy, r = params
                path = NSBezierPath.bezierPathWithOvalInRect_(NSMakeRect(cx - r, cy - r, 2 * r, 2 * r))
            path.setLineWidth_(icons.STROKE)
            path.setLineCapStyle_(1)   # round
            path.fill() if filled else path.stroke()
    finally:
        NSGraphicsContext.restoreGraphicsState()
    image = NSImage.alloc().initWithSize_((ICON_SIZE, ICON_SIZE))
    image.addRepresentation_(rep)
    image.setTemplate_(True)
    return image


# ---- small widgets --------------------------------------------------------------------------

class _Action(NSObject):
    """A target for one button or menu click. Controls keep their target weakly, so the shell
    holds every one of these for as long as the window lives."""

    def initWithFn_(self, fn):
        self = objc.super(_Action, self).init()
        if self is not None:
            self.fn = fn
        return self

    @objc.IBAction
    def fire_(self, sender):
        self.fn(sender)


def _label(text: str, *, bold: bool = False, size: float = 13.0, secondary: bool = False,
           wrap: bool = True) -> "NSTextField":
    label = NSTextField.wrappingLabelWithString_(text) if wrap else NSTextField.labelWithString_(text)
    label.setFont_(NSFont.boldSystemFontOfSize_(size) if bold else NSFont.systemFontOfSize_(size))
    if secondary:
        label.setTextColor_(NSColor.secondaryLabelColor())
    if wrap:
        label.setPreferredMaxLayoutWidth_(TEXT_WIDTH)
        label.widthAnchor().constraintEqualToConstant_(TEXT_WIDTH).setActive_(True)
    return label


def _stack(views, *, vertical: bool = True, spacing: float = 6.0) -> "NSStackView":
    stack = NSStackView.stackViewWithViews_(views)
    stack.setOrientation_(1 if vertical else 0)
    stack.setSpacing_(spacing)
    stack.setAlignment_(1 if vertical else 512)   # leading edge / centre Y
    return stack


def _window(title: str, width: float = WINDOW_WIDTH, height: float = 400.0) -> "NSWindow":
    window = NSWindow.alloc().initWithContentRect_styleMask_backing_defer_(
        NSMakeRect(0, 0, width, height), NSWindowStyleMaskTitled | NSWindowStyleMaskClosable,
        NSBackingStoreBuffered, True)
    window.setTitle_(title)
    window.setReleasedWhenClosed_(False)
    window.center()
    return window


def _fit(window: "NSWindow", stack: "NSStackView") -> None:
    size = stack.fittingSize()
    target = (max(size.width, WINDOW_WIDTH), size.height)
    current = window.contentView().frame().size
    if abs(current.width - target[0]) > 0.5 or abs(current.height - target[1]) > 0.5:
        window.setContentSize_(target)


def _bring_front(window: "NSWindow") -> None:
    NSApplication.sharedApplication().activateIgnoringOtherApps_(True)
    window.makeKeyAndOrderFront_(None)


# ---- the guide window -----------------------------------------------------------------------

class GuideWindow:
    """Draws `Guide.rows()`. All state lives in the guide; `reload` re-reads it."""

    def __init__(self, controller: AppController) -> None:
        self.controller = controller
        self._keep: list = []
        self._rows: dict[str, dict] = {}
        self.window = _window("Set up Sayso")
        self._build()

    def _button(self, title: str, fn: Callable[[], None]) -> "NSButton":
        target = _Action.alloc().initWithFn_(lambda _sender: fn())
        self._keep.append(target)
        button = NSButton.buttonWithTitle_target_action_(title, target, "fire:")
        return button

    def _build(self) -> None:
        views = [_label("Set up Sayso", bold=True, size=18),
                 _label(guide_mod.INTRO, secondary=True)]
        guide = self.controller.guide
        for row in guide.rows():
            title = _label(row.title, bold=True)
            message = _label(row.message, secondary=True)
            main = self._button(row.button or "Continue",
                                lambda step=row.step: self._act(step))
            settings_link = self._button("Open System Settings",
                                         lambda step=row.step: guide.open_pane_for(step))
            cancel = self._button("Cancel", self.controller.guide.cancel_download)
            bar = NSProgressIndicator.alloc().initWithFrame_(NSMakeRect(0, 0, 300, 12))
            bar.setStyle_(0)
            bar.setIndeterminate_(False)
            bar.setMinValue_(0.0)
            bar.setMaxValue_(1.0)
            buttons = _stack([main, settings_link, cancel], vertical=False, spacing=8)
            parts = [title, message]
            field = None
            if row.step == guide_mod.TRY_IT:
                field = NSTextField.alloc().initWithFrame_(NSMakeRect(0, 0, TEXT_WIDTH, 24))
                field.setPlaceholderString_("Your dictated words will appear here")
                field.widthAnchor().constraintEqualToConstant_(TEXT_WIDTH).setActive_(True)
                parts.append(field)
            else:
                parts += [bar, buttons]
            group = _stack(parts, spacing=4)
            views.append(group)
            self._rows[row.step] = dict(title=title, message=message, main=main, link=settings_link,
                                        cancel=cancel, bar=bar, buttons=buttons, field=field)
        footer = _label(guide_mod.UNSIGNED_NOTE, secondary=True, size=11)
        learn = self._button("Learn more", lambda: webbrowser.open(guide_mod.UNSIGNED_LINK))
        done = self._button("Close", lambda: self.window.close())
        views += [footer, _stack([learn, done], vertical=False, spacing=8)]
        self.stack = _stack(views, spacing=14)
        self.stack.setEdgeInsets_((20, 20, 20, 20))
        self.window.setContentView_(self.stack)
        self.reload()

    def _act(self, step: str) -> None:
        self.controller.guide.act(step)
        self.reload()

    def reload(self) -> None:
        guide = self.controller.guide
        for row in guide.rows():
            w = self._rows[row.step]
            mark = {"done": "Done", "skipped": "Not needed", "todo": ""}[row.status]
            w["title"].setStringValue_(row.title + (f"  -  {mark}" if mark else ""))
            w["message"].setStringValue_(row.message)
            downloading = row.progress is not None and row.progress.can_cancel
            w["main"].setTitle_(row.button or "Continue")
            w["main"].setHidden_(not row.button or row.status != "todo")
            permission = row.step in (guide_mod.MICROPHONE, guide_mod.ACCESSIBILITY, guide_mod.INPUT_MONITORING)
            w["link"].setHidden_(not (permission and row.status == "todo")
                                 or row.button == "Open System Settings")
            w["cancel"].setHidden_(not downloading)
            show_bar = row.progress is not None and row.progress.state in ("downloading", "verifying")
            w["bar"].setHidden_(not show_bar)
            if row.progress is not None:
                w["bar"].setDoubleValue_(row.progress.fraction)
        _fit(self.window, self.stack)

    def show(self) -> None:
        self.reload()
        _bring_front(self.window)


# ---- the Check Setup window -----------------------------------------------------------------

class ReportWindow:
    def __init__(self, controller: AppController) -> None:
        self.controller = controller
        self._keep: list = []
        self.window = _window("Check Setup", height=420)
        self.text = NSTextView.alloc().initWithFrame_(NSMakeRect(0, 0, WINDOW_WIDTH - 40, 260))
        self.text.setEditable_(False)
        self.text.setFont_(NSFont.systemFontOfSize_(13))
        scroll = NSScrollView.alloc().initWithFrame_(NSMakeRect(0, 0, WINDOW_WIDTH - 40, 260))
        scroll.setHasVerticalScroller_(True)
        scroll.setDocumentView_(self.text)
        scroll.widthAnchor().constraintEqualToConstant_(WINDOW_WIDTH - 40).setActive_(True)
        scroll.heightAnchor().constraintEqualToConstant_(260).setActive_(True)
        self.mic = _label("Sayso opens the microphone only when you click Test Microphone.",
                          secondary=True)
        buttons = []
        self.mic_button = None
        for title, fn in (("Test Microphone", controller.test_microphone),
                          ("Check Again", controller.check_setup),
                          ("Setup Guide…", lambda: controller.handle(mm.ACT_GUIDE))):
            target = _Action.alloc().initWithFn_(lambda _s, fn=fn: fn())
            self._keep.append(target)
            buttons.append(NSButton.buttonWithTitle_target_action_(title, target, "fire:"))
            if title == "Test Microphone":
                self.mic_button = buttons[-1]
        # No heading: the title bar already says Check Setup.
        stack = _stack([scroll, self.mic, _stack(buttons, vertical=False, spacing=8)], spacing=12)
        stack.setEdgeInsets_((20, 20, 20, 20))
        self.window.setContentView_(stack)
        _fit(self.window, stack)

    def set_lines(self, lines: list[report.ReportLine] | None) -> None:
        if lines is None:
            self.text.setString_("Checking…")
            return
        marks = {report.OK: "OK", report.ATTENTION: "Needs attention", report.NOTE: "Note"}
        self.text.setString_("\n\n".join(f"{marks[l.status]}: {l.label}\n{l.text}" for l in lines))

    def set_mic(self, text: str | None) -> None:
        self.mic.setStringValue_("Listening…" if text is None else text)

    def show(self) -> None:
        # While Sayso is listening it holds the microphone, so the test is off and says why.
        listening = self.controller.state.snapshot().phase == "ready"
        self.mic_button.setEnabled_(not listening)
        if listening:
            self.set_mic(MIC_IN_USE)
        _bring_front(self.window)


# ---- the shell ------------------------------------------------------------------------------

class _Delegate(NSObject):
    def initWithShell_(self, shell):
        self = objc.super(_Delegate, self).init()
        if self is not None:
            self.shell = shell
        return self

    def menuNeedsUpdate_(self, menu):
        self.shell.rebuild_menu(menu)

    @objc.IBAction
    def menuAction_(self, sender):
        self.shell.controller.handle(str(sender.representedObject()))

    @objc.IBAction
    def tick_(self, timer):
        self.shell.tick()


def build_menu(items: list[mm.MenuItem], delegate: "_Delegate", menu: "NSMenu | None" = None) -> "NSMenu":
    menu = menu or NSMenu.alloc().init()
    menu.setAutoenablesItems_(False)
    menu.removeAllItems()
    for item in items:
        if item.kind == mm.KIND_SEPARATOR:
            menu.addItem_(NSMenuItem.separatorItem())
            continue
        # A key equivalent is used with Command (NSMenuItem's default modifier): "q" is Command-Q.
        entry = NSMenuItem.alloc().initWithTitle_action_keyEquivalent_(item.title, None, item.key)
        if item.tip:
            entry.setToolTip_(item.tip)
        if item.kind == mm.KIND_HEADER:
            entry.setEnabled_(False)
        else:
            entry.setTarget_(delegate)
            entry.setAction_("menuAction:")
            entry.setRepresentedObject_(item.action)
            entry.setEnabled_(item.enabled)
            entry.setState_(1 if item.checked else 0)
        entry.setIndentationLevel_(item.indent)
        menu.addItem_(entry)
    return menu


class AppKitShell:
    """Implements `controller.Shell`. `controller` is set by `bind`."""

    def __init__(self) -> None:
        self.controller: AppController | None = None
        self.delegate = _Delegate.alloc().initWithShell_(self)
        self.icons = {state: draw_icon(state) for state in ICON_STATES}
        self.status_item = None
        self.menu = None
        self._guide: GuideWindow | None = None
        self._report: ReportWindow | None = None
        self._last_icon = None
        self._ticks = 0
        self.bar = None   # the recording bar (bar.py), when its setting is not Off
        self._bar_failed = False

    def bind(self, controller: AppController) -> None:
        self.controller = controller

    def install_status_item(self) -> None:
        self.status_item = NSStatusBar.systemStatusBar().statusItemWithLength_(NSVariableStatusItemLength)
        self.menu = build_menu(self.controller.menu(), self.delegate)
        self.menu.setDelegate_(self.delegate)
        self.status_item.setMenu_(self.menu)
        self.update_icon()

    def rebuild_menu(self, menu) -> None:
        build_menu(self.controller.menu(), self.delegate, menu)

    def update_icon(self) -> None:
        snap = self.controller.state.snapshot()
        if snap.icon != self._last_icon and self.status_item is not None:
            self._last_icon = snap.icon
            button = self.status_item.button()
            button.setImage_(self.icons[snap.icon])
            button.setToolTip_(snap.status_line)

    def tick(self) -> None:
        self.controller.tick()
        self.update_icon()
        self._ticks += 1
        if self._guide is not None and self._ticks % GUIDE_POLL_EVERY == 0 and self._guide.window.isVisible():
            self.controller.guide.refresh()
            self._guide.reload()
        self.sync_bar()

    def sync_bar(self) -> None:
        """Build, change or remove the recording bar to match the setting. Off means no bar at
        all: no panel, no timer, no level meter on the microphone. A bar that fails to build or
        sync says so once on stderr and stays off for this run; the rest of the tick goes on."""
        if self._bar_failed:
            return
        try:
            self._sync_bar()
        except Exception as exc:  # noqa: BLE001 - the bar must never stop the menu's tick
            self._bar_failed = True
            print(f"recording bar: {type(exc).__name__}", file=sys.stderr, flush=True)
            bar, self.bar = self.bar, None
            if bar is not None:
                try:
                    bar.close()
                except Exception:  # noqa: BLE001
                    pass

    def _sync_bar(self) -> None:
        cfg = self.controller.cfg.recording_bar
        if cfg.show == "off":
            if self.bar is not None:
                bar, self.bar = self.bar, None
                bar.close()
            return
        if self.bar is None:
            from .bar import RecordingBar

            self.bar = RecordingBar(self.controller)
            self.bar.start()
        self.bar.sync(cfg)

    # ---- Shell -------------------------------------------------------------------------------

    def on_main(self, fn: Callable[[], None]) -> None:
        AppHelper.callAfter(fn)

    def show_guide(self) -> None:
        if self._guide is None:
            self._guide = GuideWindow(self.controller)
        self._guide.show()

    def refresh_guide(self) -> None:
        if self._guide is not None:
            self._guide.reload()

    def show_report(self, lines) -> None:
        if self._report is None:
            self._report = ReportWindow(self.controller)
        self._report.set_lines(lines)
        self._report.show()

    def show_mic_result(self, text) -> None:
        if self._report is not None:
            self._report.set_mic(text)

    def show_about(self, version: str, credits: str) -> None:
        """The standard About panel: the app icon, name and version, and the credits text. The
        name is given because a run from source would otherwise say "Python"."""
        app = NSApplication.sharedApplication()
        app.activateIgnoringOtherApps_(True)
        app.orderFrontStandardAboutPanelWithOptions_({
            NSAboutPanelOptionApplicationName: "Sayso",
            NSAboutPanelOptionApplicationVersion: version,
            # Empty, or AppKit adds the bundle's build number (or Python's) in brackets.
            NSAboutPanelOptionVersion: "",
            NSAboutPanelOptionCredits: NSAttributedString.alloc().initWithString_(credits),
        })

    def alert(self, title: str, text: str, button: str = "") -> bool:
        NSApplication.sharedApplication().activateIgnoringOtherApps_(True)
        box = NSAlert.alloc().init()
        box.setMessageText_(title)
        box.setInformativeText_(text)
        if not button:
            box.addButtonWithTitle_("OK")   # informational only
            box.runModal()
            return False
        box.addButtonWithTitle_(button)     # the first button is the default
        box.addButtonWithTitle_("Cancel")
        return box.runModal() == NSAlertFirstButtonReturn

    def open_folder(self, path: Path) -> None:
        NSWorkspace.sharedWorkspace().openURL_(NSURL.fileURLWithPath_(str(path)))

    def copy_text(self, text: str) -> None:
        board = NSPasteboard.generalPasteboard()
        board.clearContents()
        board.setString_forType_(text, NSPasteboardTypeString)

    def quit(self) -> None:
        NSApplication.sharedApplication().terminate_(None)


def run_app() -> int:
    """Start the menu bar app and run until Quit."""
    app = NSApplication.sharedApplication()
    app.setActivationPolicy_(NSApplicationActivationPolicyAccessory)
    shell = AppKitShell()
    controller = AppController(shell)
    shell.bind(controller)
    shell.install_status_item()
    controller.launch()
    shell.update_icon()
    shell.sync_bar()
    # Added to the common modes, or the icon freezes while a menu is open.
    timer = NSTimer.timerWithTimeInterval_target_selector_userInfo_repeats_(
        TICK_SECONDS, shell.delegate, "tick:", None, True)
    NSRunLoop.currentRunLoop().addTimer_forMode_(timer, NSRunLoopCommonModes)
    # Ctrl+C when started from a terminal. The handler runs on the main thread, between ticks.
    signal.signal(signal.SIGINT, lambda *_: controller.quit())
    app.run()
    return 0


# ---- the build check ------------------------------------------------------------------------

class _QuietShell:
    """A shell that shows nothing, for `selftest --ui`."""

    def on_main(self, fn): ...
    def show_guide(self): ...
    def refresh_guide(self): ...
    def show_report(self, lines): ...
    def show_mic_result(self, text): ...
    def show_about(self, version, credits): ...
    def alert(self, title, text, button=""): return False
    def open_folder(self, path): ...
    def copy_text(self, text): ...
    def quit(self): ...


def window_server_available() -> bool:
    """False in a session with no window server (an SSH login, some CI), where creating AppKit
    windows would abort the process."""
    from Quartz import CGSessionCopyCurrentDictionary

    return CGSessionCopyCurrentDictionary() is not None


FRAMEWORKS = ("AppKit", "AVFoundation", "ServiceManagement", "Quartz", "ApplicationServices")


def framework_problems() -> list[str]:
    """What the app needs from PyObjC that is missing: a framework that does not import, a symbol
    the permission code calls, the login item class. Needs no window server and shows nothing."""
    import importlib

    from .permissions import MacPermissions

    problems = []
    for name in FRAMEWORKS:
        try:
            importlib.import_module(name)
        except Exception as exc:  # noqa: BLE001 - name the framework, not the traceback
            problems.append(f"cannot import {name} ({type(exc).__name__})")
    if problems:
        return problems
    problems += [f"missing PyObjC symbol {name}" for name in MacPermissions().self_check()]
    if objc.lookUpClass("SMAppService") is None:
        problems.append("SMAppService is not available")
    return problems


def build_for_selftest() -> list[str]:
    """Make the menu, the icons, both windows and the recording bar without showing any of them,
    and read the permission statuses (which never prompt). Returns problems; empty means fine."""
    from ..config import Config
    from .permissions import MacLoginItem, MacPermissions

    app = NSApplication.sharedApplication()
    app.setActivationPolicy_(NSApplicationActivationPolicyAccessory)
    problems: list[str] = []
    permissions = MacPermissions()
    problems += [f"missing PyObjC symbol {name}" for name in permissions.self_check()]
    if objc.lookUpClass("SMAppService") is None:
        problems.append("SMAppService is not available")
    if not problems:
        try:
            for state in ICON_STATES:
                if not draw_icon(state).isTemplate():
                    problems.append(f"icon {state} is not a template image")
            shell = AppKitShell()
            controller = AppController(_QuietShell(), load_cfg=lambda: Config(),
                                       permissions=permissions, login=MacLoginItem(),
                                       guide_seen=lambda: True, mark_guide_seen=lambda: None)
            shell.bind(controller)
            menu = build_menu(controller.menu(), shell.delegate)
            if menu.numberOfItems() < 8:
                problems.append("the menu came out too short")
            GuideWindow(controller)
            ReportWindow(controller)
            from .bar import build_for_selftest as build_bar

            problems += build_bar(controller)
        except Exception as exc:  # noqa: BLE001 - the check must name the failure, not crash
            problems.append(f"{type(exc).__name__}: {exc}")
    return problems
