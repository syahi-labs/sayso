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
from pathlib import Path
from typing import Callable

import objc
from AppKit import (NSAboutPanelOptionApplicationName, NSAboutPanelOptionApplicationVersion,
                    NSAboutPanelOptionCredits, NSAboutPanelOptionVersion,
                    NSAccessibilityAnnouncementKey, NSAccessibilityAnnouncementRequestedNotification,
                    NSAccessibilityGroupRole, NSAccessibilityPostNotificationWithUserInfo,
                    NSAccessibilityPriorityHigh, NSAccessibilityPriorityKey, NSAlert,
                    NSAlertFirstButtonReturn, NSAnimationContext, NSApplication,
                    NSApplicationActivationPolicyAccessory, NSBackingStoreBuffered, NSBezierPath,
                    NSBitmapImageRep, NSBox, NSBoxSeparator, NSButton, NSColor,
                    NSEventModifierFlagCommand, NSFont, NSGraphicsContext, NSImage, NSImageView, NSMakeRect, NSMenu,
                    NSMenuItem, NSPasteboard, NSPasteboardTypeString, NSProgressIndicator,
                    NSScrollView, NSStackView, NSStackViewGravityLeading,
                    NSStackViewGravityTrailing, NSStatusBar, NSTextField, NSTextView, NSTimer,
                    NSVariableStatusItemLength, NSView, NSWindow, NSWindowStyleMaskClosable,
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
           wrap: bool = True, width: float = TEXT_WIDTH) -> "NSTextField":
    label = NSTextField.wrappingLabelWithString_(text) if wrap else NSTextField.labelWithString_(text)
    label.setFont_(NSFont.boldSystemFontOfSize_(size) if bold else NSFont.systemFontOfSize_(size))
    if secondary:
        label.setTextColor_(NSColor.secondaryLabelColor())
    if wrap:
        label.setPreferredMaxLayoutWidth_(width)
        label.widthAnchor().constraintEqualToConstant_(width).setActive_(True)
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

GUIDE_WIDTH, GUIDE_HEIGHT = 700, 430
SIDEBAR_WIDTH = 170
GUIDE_INSETS = (24, 20, 20, 24)            # top, left, bottom, right
CONTENT_WIDTH = GUIDE_WIDTH - GUIDE_INSETS[1] - GUIDE_INSETS[3] - SIDEBAR_WIDTH - 2 * 20 - 1
FADE_SECONDS = 0.18

# The symbol and colour beside each step in the step list, and what VoiceOver says for it.
STEP_MARKS = {
    "done": ("checkmark.circle.fill", "systemGreenColor", "done"),
    "skipped": ("minus.circle", "secondaryLabelColor", "skipped"),
    "current": ("circle.inset.filled", "controlAccentColor", "current step"),
    "todo": ("circle", "tertiaryLabelColor", "not done yet"),
}


def _symbol(name: str, description: str) -> "NSImage":
    return NSImage.imageWithSystemSymbolName_accessibilityDescription_(name, description)


def _reduce_motion() -> bool:
    try:
        return bool(NSWorkspace.sharedWorkspace().accessibilityDisplayShouldReduceMotion())
    except Exception:  # noqa: BLE001 - when in doubt, do not animate
        return True


def _announce(window: "NSWindow", text: str) -> None:
    """Have VoiceOver read `text` (the new step's heading). Does nothing without VoiceOver."""
    try:
        NSAccessibilityPostNotificationWithUserInfo(
            window, NSAccessibilityAnnouncementRequestedNotification,
            {NSAccessibilityAnnouncementKey: text,
             NSAccessibilityPriorityKey: NSAccessibilityPriorityHigh})
    except Exception:  # noqa: BLE001 - an announcement is a nicety
        pass


class _GuideDelegate(NSObject):
    """Hears that the person closes the guide, with the red button or Command-W. macOS asks this
    question only then. When Sayso quits with the guide open, which macOS itself offers after
    Input Monitoring, the window goes without a question, so the guide is not taken for closed."""

    @objc.typedSelector(b"Z@:@")
    def windowShouldClose_(self, sender):
        controller = getattr(self, "controller", None)
        if controller is not None:
            controller.guide_closed()
        return True


def _says_why(view) -> bool:
    """The page says why Sayso does not run, or what it waits for."""
    return (view.heading == guide_mod.NOT_RUNNING
            or view.message in (guide_mod.STARTING, guide_mod.STEP_OPEN))


def _spoken(view) -> str:
    """What VoiceOver hears of a page that comes on show."""
    if view.script_choice is not None:   # its heading is only a name, and Continue takes the choice
        return f"{view.heading}. {view.detail or view.message}"
    return f"{view.heading}. {view.message}" if _says_why(view) else view.heading


class GuideWindow:
    """Draws `Guide.view()` and `Guide.rows()`: a step list on the left with a green check for
    each finished step, and the one step on show on the right with its single default button
    (blue, Return). All state lives in the guide; `reload` re-reads it. The window keeps one size,
    so it never jumps as steps change."""

    def __init__(self, controller: AppController) -> None:
        self.controller = controller
        self._keep: list = []
        self._step_rows: dict[str, tuple] = {}
        self._shown_step: str | None = None
        self._shown_words: tuple[str, str, str] | None = None
        self.window = _window("Set Up Sayso", GUIDE_WIDTH, GUIDE_HEIGHT)
        self._delegate = _GuideDelegate.alloc().init()   # the window keeps it weakly
        self._delegate.controller = controller
        self.window.setDelegate_(self._delegate)
        self.window.setAutorecalculatesKeyViewLoop_(True)
        self._build()

    def _button(self, title: str, fn: Callable[[], None]) -> "NSButton":
        target = _Action.alloc().initWithFn_(lambda _sender: fn())
        self._keep.append(target)
        return NSButton.buttonWithTitle_target_action_(title, target, "fire:")

    def _build(self) -> None:
        # The step list.
        side = []
        for step in guide_mod.STEPS:
            mark = NSImageView.alloc().initWithFrame_(NSMakeRect(0, 0, 16, 16))
            mark.widthAnchor().constraintEqualToConstant_(16).setActive_(True)
            mark.heightAnchor().constraintEqualToConstant_(16).setActive_(True)
            mark.setAccessibilityElement_(False)   # the label says the status
            name = _label(guide_mod.TITLES[step], wrap=False)
            row = _stack([mark, name], vertical=False, spacing=8)
            side.append(row)
            self._step_rows[step] = (row, mark, name)
        sidebar = _stack(side, spacing=10)
        sidebar.widthAnchor().constraintEqualToConstant_(SIDEBAR_WIDTH).setActive_(True)
        sidebar.setAccessibilityElement_(True)   # a stack view is not one by default
        sidebar.setAccessibilityRole_(NSAccessibilityGroupRole)
        sidebar.setAccessibilityLabel_("Setup steps")

        line = NSBox.alloc().initWithFrame_(NSMakeRect(0, 0, 1, 100))
        line.setBoxType_(NSBoxSeparator)
        line.widthAnchor().constraintEqualToConstant_(1).setActive_(True)
        line.heightAnchor().constraintEqualToConstant_(
            GUIDE_HEIGHT - GUIDE_INSETS[0] - GUIDE_INSETS[2]).setActive_(True)

        # The step on show.
        self.counter = _label("", secondary=True, size=11, width=CONTENT_WIDTH)
        self.check = NSImageView.alloc().initWithFrame_(NSMakeRect(0, 0, 22, 22))
        self.check.setImage_(_symbol("checkmark.circle.fill", "Done"))
        self.check.setContentTintColor_(NSColor.systemGreenColor())
        self.check.widthAnchor().constraintEqualToConstant_(22).setActive_(True)
        self.check.heightAnchor().constraintEqualToConstant_(22).setActive_(True)
        self.heading = _label("", bold=True, size=20, wrap=False)
        heading_row = _stack([self.check, self.heading], vertical=False, spacing=8)
        self.message = _label("", size=13, width=CONTENT_WIDTH)
        self.detail = _label("", secondary=True, size=12, width=CONTENT_WIDTH)
        self.link = self._button(guide_mod.LEARN_MORE, self._open_link)
        self.link.setBordered_(False)
        self.link.setContentTintColor_(NSColor.linkColor())

        # Both radio buttons share one superview and one action, so AppKit treats them as one
        # group: arrow keys move between them and VoiceOver says "1 of 2".
        self.radios: dict[str, "NSButton"] = {}
        pick = _Action.alloc().initWithFn_(
            lambda sender: self._choose(guide_mod.SCRIPT_CHOICES[int(sender.tag())]))
        self._keep.append(pick)
        choices = []
        for index, script in enumerate(guide_mod.SCRIPT_CHOICES):
            radio = NSButton.radioButtonWithTitle_target_action_(
                guide_mod.SCRIPT_LABELS[script], pick, "fire:")
            radio.setTag_(index)
            radio.setAccessibilityLabel_(f"{guide_mod.SCRIPT_LABELS[script]}, for example "
                                         f"{guide_mod.SCRIPT_EXAMPLES[script]}")
            example = _label(guide_mod.SCRIPT_EXAMPLES[script], size=17, wrap=False)
            example.setAccessibilityElement_(False)   # the radio button already says it
            indented = _stack([example], vertical=False)
            indented.setEdgeInsets_((0, 22, 8, 0))
            choices += [radio, indented]
            self.radios[script] = radio
        self.choices = _stack(choices, spacing=2)

        self.box = NSTextField.alloc().initWithFrame_(NSMakeRect(0, 0, CONTENT_WIDTH, 64))
        self.box.setPlaceholderString_("Your words appear here")
        self.box.setAccessibilityLabel_("Try it box")
        self.box.cell().setWraps_(True)
        self.box.cell().setScrollable_(False)
        self.box.setUsesSingleLineMode_(False)
        self.box.widthAnchor().constraintEqualToConstant_(CONTENT_WIDTH).setActive_(True)
        self.box.heightAnchor().constraintEqualToConstant_(64).setActive_(True)

        self.bar = NSProgressIndicator.alloc().initWithFrame_(NSMakeRect(0, 0, CONTENT_WIDTH, 12))
        self.bar.setStyle_(0)
        self.bar.setIndeterminate_(False)
        self.bar.setMinValue_(0.0)
        self.bar.setMaxValue_(1.0)
        self.bar.setAccessibilityLabel_("Download progress")
        self.bar.widthAnchor().constraintEqualToConstant_(CONTENT_WIDTH).setActive_(True)

        self.back = self._button(guide_mod.BACK, self._back)
        self.back.setKeyEquivalent_("[")
        self.back.setKeyEquivalentModifierMask_(NSEventModifierFlagCommand)   # Command-[
        self.skip = self._button(guide_mod.SKIP, self._skip)
        # Under the Dictation line, link-style, like Learn More: the bottom row keeps at most
        # three buttons, so it always fits.
        self.other = self._button(guide_mod.OPEN_DICTATION_SETTINGS, self._secondary)
        self.other.setBordered_(False)
        self.other.setContentTintColor_(NSColor.linkColor())
        self.cancel = self._button(guide_mod.CANCEL, self._cancel)
        self.cancel.setKeyEquivalent_("\x1b")             # Esc
        self.primary = self._button(guide_mod.CONTINUE, self._primary)
        self.primary.setKeyEquivalent_("\r")              # the default button: blue, Return
        buttons = NSStackView.alloc().initWithFrame_(NSMakeRect(0, 0, CONTENT_WIDTH, 32))
        buttons.setOrientation_(0)
        buttons.setSpacing_(8)
        buttons.addView_inGravity_(self.back, NSStackViewGravityLeading)
        for button in (self.skip, self.cancel, self.primary):
            buttons.addView_inGravity_(button, NSStackViewGravityTrailing)
        buttons.widthAnchor().constraintEqualToConstant_(CONTENT_WIDTH).setActive_(True)
        # A fixed height, or the row loses it when Back is hidden and drifts up the window.
        buttons.heightAnchor().constraintEqualToConstant_(32).setActive_(True)

        # The step's views hang from the top, the buttons sit on the bottom edge. Pinned with
        # constraints, not stack gravity, so a short step never floats.
        top = _stack([self.counter, heading_row, self.message, self.choices, self.box, self.bar,
                      self.detail, self.other, self.link], spacing=12)
        content = NSView.alloc().initWithFrame_(NSMakeRect(0, 0, CONTENT_WIDTH, 300))
        content.setTranslatesAutoresizingMaskIntoConstraints_(False)
        for view in (top, buttons):
            view.setTranslatesAutoresizingMaskIntoConstraints_(False)
            content.addSubview_(view)
            view.leadingAnchor().constraintEqualToAnchor_(content.leadingAnchor()).setActive_(True)
        top.topAnchor().constraintEqualToAnchor_(content.topAnchor()).setActive_(True)
        buttons.bottomAnchor().constraintEqualToAnchor_(content.bottomAnchor()).setActive_(True)
        content.widthAnchor().constraintEqualToConstant_(CONTENT_WIDTH).setActive_(True)
        content.heightAnchor().constraintEqualToConstant_(
            GUIDE_HEIGHT - GUIDE_INSETS[0] - GUIDE_INSETS[2]).setActive_(True)
        self.content = content
        self.row = buttons

        root = NSStackView.alloc().initWithFrame_(NSMakeRect(0, 0, GUIDE_WIDTH, GUIDE_HEIGHT))
        root.setOrientation_(0)
        root.setAlignment_(3)      # top
        root.setSpacing_(20)
        root.setEdgeInsets_(GUIDE_INSETS)
        for view in (sidebar, line, content):
            root.addArrangedSubview_(view)
        self.window.setContentView_(root)
        self.window.setContentSize_((GUIDE_WIDTH, GUIDE_HEIGHT))
        self.window.setInitialFirstResponder_(self.primary)
        self.reload()

    # ---- clicks ------------------------------------------------------------------------------

    def _primary(self) -> None:
        # The pages as they were drawn: asked again, the guide can be further already, when a
        # start fails within a moment say, and `reload` tells that by itself.
        before = self._drawn
        if self.controller.guide.primary():
            self.controller.guide_closed()   # the last button: nobody asks about this closing
            self.window.close()
            return
        self.reload()
        after = self._drawn
        same = after == before and after.heading == guide_mod.NOT_RUNNING   # Try Again looked
        unsaved = after.script_choice is not None and after.detail          # Continue tried
        if same or unsaved:
            self._step_changed(after, animate=True)

    def _back(self) -> None:
        self.controller.guide.back()
        self.reload()

    def _secondary(self) -> None:
        self.controller.guide.secondary()
        self.reload()

    def _skip(self) -> None:
        self.controller.guide.skip()
        self.reload()

    def _cancel(self) -> None:
        self.controller.guide.cancel_download()
        self.reload()

    def _choose(self, script: str) -> None:
        self.controller.guide.choose_script(script)
        self.reload()

    def _open_link(self) -> None:
        link = self.controller.guide.view().link
        if link:
            self.controller.shell.open_link(link[1])

    # ---- drawing -----------------------------------------------------------------------------

    def reload(self) -> None:
        guide = self.controller.guide
        view = self._drawn = guide.view()
        steps = guide.steps()
        for row in guide.rows():
            _stack_row, mark, name = self._step_rows[row.step]
            key = "current" if row.current and row.status == "todo" else row.status
            symbol, colour, words = STEP_MARKS[key]
            mark.setImage_(_symbol(symbol, words))
            mark.setContentTintColor_(getattr(NSColor, colour)())
            name.setFont_(NSFont.boldSystemFontOfSize_(13) if row.current
                          else NSFont.systemFontOfSize_(13))
            name.setTextColor_(NSColor.labelColor() if row.status != "skipped" or row.current
                               else NSColor.secondaryLabelColor())
            name.setAccessibilityLabel_(f"{row.title}, {words}")
        for step, (stack_row, _mark, _name) in self._step_rows.items():
            stack_row.setHidden_(step not in steps)

        self.counter.setStringValue_(f"Step {view.number} of {view.total}")
        self.heading.setStringValue_(view.heading)
        self.check.setHidden_(view.status != "done")
        self.message.setStringValue_(view.message)
        self.detail.setStringValue_(view.detail)
        self.detail.setHidden_(not view.detail)
        self.link.setHidden_(view.link is None)
        if view.link is not None:
            self.link.setTitle_(view.link[0])
        self.choices.setHidden_(view.script_choice is None)
        for script, radio in self.radios.items():
            radio.setState_(1 if script == view.script_choice else 0)
        self.box.setHidden_(not view.shows_try_box)
        downloading = view.progress is not None and view.progress.state in ("downloading", "verifying")
        self.bar.setHidden_(not downloading)
        if view.progress is not None:
            self.bar.setDoubleValue_(view.progress.fraction)
        self.back.setHidden_(not view.can_back)
        self.skip.setHidden_(not view.can_skip)
        self.other.setHidden_(not view.secondary)
        if view.secondary:
            self.other.setTitle_(view.secondary)
        self.cancel.setHidden_(not view.can_cancel)
        self.primary.setTitle_(view.primary)
        self.primary.setEnabled_(view.primary_enabled)
        if view.step == guide_mod.FINISHED and view.status == guide_mod.DONE:
            # Nothing is left to come back for, also when the person quits Sayso here. At a start
            # the guide could not tell: it reads the Globe key setting only while it is open.
            self.controller.guide_closed()

        # What VoiceOver hears when it changes while the step stays: also why Sayso does not run.
        words = (view.status, view.heading, view.message if _says_why(view) else "")
        if view.step != self._shown_step:
            first = self._shown_step is None
            self._shown_step, self._shown_words = view.step, words
            self._step_changed(view, animate=not first)
        elif words != self._shown_words:
            finished = view.status == "done" and self._shown_words[0] != "done"
            told = words[1:] != self._shown_words[1:]
            self._shown_words = words
            if (finished or told) and self.window.isVisible():
                # The step finished by itself (a grant, the download, the Try it dictation), or
                # Sayso started, did not start, or ended.
                _announce(self.window, f"{view.heading}, done" if finished
                          else f"{view.heading}. {view.message}")

    def _step_changed(self, view, *, animate: bool) -> None:
        """A new step came on show: fade it in (not with Reduce Motion), tell VoiceOver, and put
        the keyboard where the step needs it."""
        # Only on screen: an animation started in a hidden window can leave the pane blank.
        if animate and self.window.isVisible() and not _reduce_motion():
            self.content.setAlphaValue_(0.0)
            NSAnimationContext.beginGrouping()
            NSAnimationContext.currentContext().setDuration_(FADE_SECONDS)
            self.content.animator().setAlphaValue_(1.0)
            NSAnimationContext.endGrouping()
        else:
            self.content.setAlphaValue_(1.0)
        if self.window.isVisible():
            _announce(self.window, _spoken(view))
            # Try it: the dictation is pasted where the keyboard focus is, so put it in the box.
            focus = self.box if view.shows_try_box else self.primary
            self.window.makeFirstResponder_(focus)

    def show(self) -> None:
        opens = not self.window.isVisible()
        self.controller.guide.resume()
        self.reload()
        _bring_front(self.window)
        if opens:   # the page was drawn before anybody could see it, so nothing was said
            _announce(self.window, _spoken(self._drawn))
        if self._drawn.shows_try_box:
            self.window.makeFirstResponder_(self.box)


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
        PLANTED["menu"] += 1
        if PLANTED["menu"] == 5:
            raise ValueError("planted: the menu was built, and the function fails after it")

    @objc.IBAction
    def menuAction_(self, sender):
        self.shell.controller.handle(str(sender.representedObject()))

    @objc.IBAction
    def tick_(self, timer):
        self.shell.tick()
        PLANTED["tick"] += 1
        if PLANTED["tick"] == 40:
            AppHelper.callAfter(planted_error)

    @objc.typedSelector(b"Z@:@Z")
    def applicationShouldHandleReopen_hasVisibleWindows_(self, app, has_visible):
        # Sayso opened again while it runs (from Finder, Launchpad or Spotlight): show its window.
        self.shell.controller.handle(mm.ACT_HOME)
        return False


PLANTED = {"menu": 0, "tick": 0}   # a trial: two errors that macOS catches and nobody sees


def planted_error() -> None:
    raise ValueError("planted: a function for later that fails")


def install_main_menu(delegate: "_Delegate") -> "NSMenu":
    """The app's main menu. Sayso has no Dock icon, so this menu is never on screen, but its keys
    work while a Sayso window is in front: Settings… (Command-Comma), Quit (Command-Q), Close
    (Command-W) and the Edit keys (Command-C, Command-V, Command-A, Command-Z), which a text field
    in an app without them would not get."""
    main = NSMenu.alloc().init()

    def submenu(title: str, entries) -> None:
        holder = NSMenuItem.alloc().initWithTitle_action_keyEquivalent_(title, None, "")
        menu = NSMenu.alloc().initWithTitle_(title)
        for name, selector, key, extra, action in entries:
            item = NSMenuItem.alloc().initWithTitle_action_keyEquivalent_(name, selector, key)
            if extra:
                item.setKeyEquivalentModifierMask_(extra)
            if action:   # a Sayso action, through the same path as the menu bar menu
                item.setTarget_(delegate)
                item.setRepresentedObject_(action)
            menu.addItem_(item)
        holder.setSubmenu_(menu)
        main.addItem_(holder)

    command, shift = 1 << 20, 1 << 17
    submenu("Sayso", [("Settings…", "menuAction:", ",", 0, mm.ACT_HOME),
                      ("Quit Sayso", "menuAction:", "q", 0, mm.ACT_QUIT)])
    submenu("Edit", [("Undo", "undo:", "z", 0, ""), ("Redo", "redo:", "z", command | shift, ""),
                     ("Cut", "cut:", "x", 0, ""), ("Copy", "copy:", "c", 0, ""),
                     ("Paste", "paste:", "v", 0, ""), ("Select All", "selectAll:", "a", 0, "")])
    submenu("Window", [("Close", "performClose:", "w", 0, ""),
                       ("Minimize", "performMiniaturize:", "m", 0, "")])
    NSApplication.sharedApplication().setMainMenu_(main)
    return main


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
        self._home = None   # the Sayso window (home/window.py), made the first time it opens
        self._last_icon = None
        self._ticks = 0
        self.bar = None   # the recording bar (bar.py), when its setting is not Off
        self._bar_failed = False
        self._home_failed = False   # the Sayso window failed to draw once: said on stderr
        self.shortcut = None   # the Use Original shortcut (global_shortcut.py)
        self._shortcut_failed = False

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
            self.controller.guide.poll()
            self._guide.reload()
        if self._home is not None and self._ticks % GUIDE_POLL_EVERY == 0:
            self.poll_home()
        self.sync_bar()
        self.sync_shortcut()

    def sync_shortcut(self) -> None:
        """Register the Use Original shortcut the settings name while Sayso is ready, and none
        otherwise (controller.shortcut_wanted); a change in the Sayso window applies here. Why it
        could not be registered goes to the controller for the Settings row. A failure says so
        once on stderr and leaves the shortcut off for this run; the rest of the tick goes on."""
        if self._shortcut_failed:
            return
        try:
            if self.shortcut is None:
                from .global_shortcut import GlobalShortcut

                self.shortcut = GlobalShortcut(self.controller.use_original)
            self.controller.use_original_status = self.shortcut.set(
                self.controller.shortcut_wanted())
        except Exception as exc:  # noqa: BLE001 - the shortcut must never stop the menu's tick
            self._shortcut_failed = True
            print(f"use original shortcut: {type(exc).__name__}", file=sys.stderr, flush=True)

    def poll_home(self) -> None:
        """Refresh the Sayso window. A page that fails to draw says so once on stderr and the
        tick goes on, so the recording bar after it still follows its setting."""
        try:
            self._home.poll()
        except Exception as exc:  # noqa: BLE001 - the window must never stop the menu's tick
            if not self._home_failed:
                self._home_failed = True
                print(f"sayso window: {type(exc).__name__}", file=sys.stderr, flush=True)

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

            self.bar = RecordingBar(self.controller, on_use_original=self.controller.use_original)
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

    def open_link(self, url: str) -> None:
        NSWorkspace.sharedWorkspace().openURL_(NSURL.URLWithString_(url))

    def show_home(self, tab: str = "") -> None:
        if self._home is None:
            from .home.window import HomeWindow

            self._home = HomeWindow(self.controller)
        if tab:
            self._home.show_tab(tab)
        self._home.show()

    def copy_text(self, text: str) -> None:
        board = NSPasteboard.generalPasteboard()
        board.clearContents()
        board.setString_forType_(text, NSPasteboardTypeString)

    def quit(self) -> None:
        self.release_shortcut()
        NSApplication.sharedApplication().terminate_(None)

    def release_shortcut(self) -> None:
        """Let go of the Use Original shortcut's keys and handler before the app ends (macOS also
        lets them go with the process). Never raises: quitting goes on."""
        shortcut, self.shortcut = self.shortcut, None
        if shortcut is not None:
            try:
                shortcut.close()
            except Exception:  # noqa: BLE001
                pass


def run_app() -> int:
    """Start the menu bar app and run until Quit."""
    app = NSApplication.sharedApplication()
    app.setActivationPolicy_(NSApplicationActivationPolicyAccessory)
    shell = AppKitShell()
    controller = AppController(shell)
    shell.bind(controller)
    shell.install_status_item()
    install_main_menu(shell.delegate)
    app.setDelegate_(shell.delegate)   # reopening Sayso shows its window
    controller.launch()
    shell.update_icon()
    shell.sync_bar()
    shell.sync_shortcut()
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
    def open_link(self, url): ...
    def copy_text(self, text): ...
    def show_home(self, tab=""): ...
    def quit(self): ...


def window_server_available() -> bool:
    """False in a session with no window server (an SSH login, some CI), where creating AppKit
    windows would abort the process."""
    from Quartz import CGSessionCopyCurrentDictionary

    return CGSessionCopyCurrentDictionary() is not None


FRAMEWORKS = ("AppKit", "AVFoundation", "ServiceManagement", "Quartz", "ApplicationServices",
              "CoreFoundation")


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
    from .global_shortcut import self_check as shortcut_check

    problems += shortcut_check()   # looks the Carbon functions up; registers nothing
    return problems


def _row_width(row) -> float:
    """The width the bottom row's visible buttons need at their natural size, with the row's
    spacing between them and at least that much between Back and the rest."""
    shown = [v for v in row.arrangedSubviews() if not v.isHidden()]
    return sum(v.fittingSize().width for v in shown) + row.spacing() * max(0, len(shown) - 1)


class _BusiestGlobe:
    """Read-only permissions for the self-test's second pass: what the real Mac says, except
    that the Globe key and macOS Dictation read as in the way, so the Globe key step shows all
    its text and buttons. Never prompts, never writes."""

    def __init__(self, real) -> None:
        self._real = real

    def __getattr__(self, name):
        return getattr(self._real, name)

    def globe_key_usage(self) -> int:
        return 2

    def dictation_enabled(self) -> bool:
        return True


def _check_guide_window(window: GuideWindow) -> list[str]:
    """Draw every step of the guide in the hidden window, and check each has a heading and a
    default button. Moves the guide only (`go_to`), so nothing is asked, saved or downloaded."""
    problems = []
    guide = window.controller.guide
    for step in guide.steps():
        guide.go_to(step)
        window.reload()
        if not window.heading.stringValue() or not window.primary.title():
            problems.append(f"the guide's {step} step came out empty")
        if window.primary.keyEquivalent() != "\r":
            problems.append(f"the guide's {step} step has no default button")
        if window.content.alphaValue() != 1.0:
            problems.append(f"the guide's {step} step is not fully visible")
        need = _row_width(window.row)
        if need > CONTENT_WIDTH:
            problems.append(f"the guide's {step} buttons need {need:.0f} pt, more than "
                            f"{CONTENT_WIDTH:.0f}")
    if window.window.isVisible():
        problems.append("the guide window was shown")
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
    from .global_shortcut import self_check as shortcut_check

    problems += shortcut_check()   # looks the Carbon functions up; registers nothing
    if not problems:
        try:
            for state in ICON_STATES:
                if not draw_icon(state).isTemplate():
                    problems.append(f"icon {state} is not a template image")
            shell = AppKitShell()
            closed: list[int] = []
            controller = AppController(_QuietShell(), load_cfg=lambda: Config(),
                                       permissions=permissions, login=MacLoginItem(),
                                       guide_seen=lambda: False, mark_guide_seen=lambda: None,
                                       guide_store=guide_mod.MemoryStore())
            # Whether a closing counts depends on what this Mac allows. Here: is it told at all?
            controller.guide_closed = lambda: closed.append(1)
            shell.bind(controller)
            menu = build_menu(controller.menu(), shell.delegate)
            if menu.numberOfItems() < 8:
                problems.append("the menu came out too short")
            window = GuideWindow(controller)
            problems += _check_guide_window(window)
            window.window.close()              # what a quit does to an open window
            if closed:
                problems.append("the guide counts as closed though nobody closed it")
            window.window.performClose_(None)  # the red button; the window was never on screen
            if closed != [1]:
                problems.append("nobody notices that the guide window was closed")
            # Once more with every step on, Fn in the way and macOS Dictation on: the fullest
            # text and the most buttons each step can show.
            busiest = AppController(_QuietShell(), load_cfg=lambda: Config(),
                                    permissions=_BusiestGlobe(permissions), login=MacLoginItem(),
                                    guide_seen=lambda: True, mark_guide_seen=lambda: None,
                                    guide_store=guide_mod.MemoryStore())
            busiest.guide.script_step = True
            window = GuideWindow(busiest)
            busiest.guide.resume()
            problems += _check_guide_window(window)
            ReportWindow(controller)
            from .bar import build_for_selftest as build_bar

            problems += build_bar(controller)
            problems += _build_home_for_selftest(controller)
        except Exception as exc:  # noqa: BLE001 - the check must name the failure, not crash
            problems.append(f"{type(exc).__name__}: {exc}")
    return problems


def _build_home_for_selftest(controller) -> list[str]:
    """Make the Sayso window and draw each of its pages, reading no file and showing nothing."""
    from .home import text as home_text
    from .home.home import Home
    from .home.window import HomeWindow

    window = HomeWindow(controller, Home(controller, load=False), autosave=False)
    for tab in home_text.TABS:
        window.show_tab(tab)
    install_main_menu(_Delegate.alloc().initWithShell_(None))
    if window.window.isVisible():
        return ["the Sayso window was shown"]
    return []
