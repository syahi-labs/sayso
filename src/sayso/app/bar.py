"""The recording bar's AppKit side: a small dark capsule at the bottom of the screen the pointer is
on. `bar_model` decides what it shows, how big it is and where it sits; this module only draws
that and turns clicks into calls.

Rules it keeps, the same as `ui.py`:
* Made and touched on the main thread only. Its own timer runs there only while something is
  happening: about 30 times a second while the bars or the dots move (10 under Reduce Motion),
  10 times a second while a result shows. Hidden or at rest there is no timer: the app's own
  tick (`ui.AppKitShell.sync_bar`) looks in on it. The thread that fetches the sound only ever
  hands over a few levels (`bar_model.LevelMeter`); clicks only queue work on the hotkey layer's
  dispatcher (`hotkey.HotkeyRemote`), so nothing here waits for the microphone.
* It sits just below the Dock's window level, so a Dock that slides in over it (an auto-hidden
  Dock) stays on top and keeps its clicks.
* VoiceOver hears each change of state once the microphone has closed (Transcribing…, Pasted,
  a problem) without moving to the bar, and the bar's buttons are its actions.
* The panel never takes the keyboard focus and never activates Sayso: the text you are typing
  into keeps it. It joins every Space, stays out of full-screen apps, and can be left out of
  screen sharing.
* Building is separate from showing. `RecordingBar(...)` makes the panel and shows nothing;
  `start()` begins the ticks. `build_for_selftest` draws every state into an offscreen bitmap.
* With the setting Off there is no bar at all: no panel, no timer, no level meter."""
from __future__ import annotations

import functools
import gc
import math
import sys
import time
import weakref
from typing import Callable

import objc
from AppKit import (NSAccessibilityAnnouncementKey,
                    NSAccessibilityAnnouncementRequestedNotification,
                    NSAccessibilityCustomAction, NSAccessibilityGroupRole,
                    NSAccessibilityPostNotificationWithUserInfo, NSAccessibilityPriorityHigh,
                    NSAccessibilityPriorityKey, NSAnimationContext, NSAppearanceNameAqua,
                    NSAppearanceNameDarkAqua, NSApplication, NSAttributedString,
                    NSBackingStoreBuffered, NSBezierPath, NSColor, NSDockWindowLevel, NSEvent,
                    NSFont, NSFontAttributeName, NSFontWeightMedium, NSFontWeightSemibold,
                    NSForegroundColorAttributeName, NSMakeRect, NSMenu, NSMenuItem, NSPanel,
                    NSScreen, NSTimer, NSTrackingActiveAlways, NSTrackingArea,
                    NSTrackingInVisibleRect, NSTrackingMouseEnteredAndExited, NSView,
                    NSWindowAnimationBehaviorNone, NSWindowCollectionBehaviorCanJoinAllSpaces,
                    NSWindowCollectionBehaviorFullScreenAuxiliary,
                    NSWindowCollectionBehaviorFullScreenNone,
                    NSWindowCollectionBehaviorIgnoresCycle, NSWindowCollectionBehaviorStationary,
                    NSWindowSharingNone, NSWindowSharingReadOnly, NSWindowStyleMaskBorderless,
                    NSWindowStyleMaskNonactivatingPanel, NSWorkspace)
from Foundation import NSObject, NSRunLoop, NSRunLoopCommonModes

from .. import pasted_in
from . import bar_model as bm
from .menu_model import ACT_FIX_PREFIX

# The capsule on a light and on a dark desktop, and the white of everything on it.
PILL_LIGHT = (23, 24, 30, 0.92)
PILL_DARK = (44, 46, 58, 0.94)
BEHAVIOUR = (NSWindowCollectionBehaviorCanJoinAllSpaces | NSWindowCollectionBehaviorStationary
             | NSWindowCollectionBehaviorIgnoresCycle | NSWindowCollectionBehaviorFullScreenNone)
# One below the Dock: over ordinary and floating windows, under a Dock that slides in.
BAR_LEVEL = NSDockWindowLevel - 1
LOST_AFTER_S = 0.5   # see RecordingBar._end_a_lost_press


def _rgba(r: float, g: float, b: float, a: float = 1.0) -> "NSColor":
    return NSColor.colorWithSRGBRed_green_blue_alpha_(r / 255, g / 255, b / 255, a)


def _hex(code: str, alpha: float = 1.0) -> "NSColor":
    code = code.lstrip("#")
    return _rgba(int(code[0:2], 16), int(code[2:4], 16), int(code[4:6], 16), alpha)


def _white(alpha: float) -> "NSColor":
    return NSColor.colorWithWhite_alpha_(1.0, alpha)


def _rect(r) -> bm.Rect:
    return (r.origin.x, r.origin.y, r.size.width, r.size.height)


def _round_rect(x: float, y: float, w: float, h: float, radius: float):
    return NSBezierPath.bezierPathWithRoundedRect_xRadius_yRadius_(NSMakeRect(x, y, w, h),
                                                                   radius, radius)


def _oval(x: float, y: float, d: float):
    return NSBezierPath.bezierPathWithOvalInRect_(NSMakeRect(x, y, d, d))


def _fonts() -> dict:
    """The font of each kind of text on the bar."""
    return {
        "label": NSFont.systemFontOfSize_weight_(13, NSFontWeightMedium),
        "meta": NSFont.monospacedDigitSystemFontOfSize_weight_(13, NSFontWeightMedium),
        "action": NSFont.systemFontOfSize_weight_(12, NSFontWeightSemibold),
        "cancel": NSFont.systemFontOfSize_weight_(15, NSFontWeightSemibold),
    }


def _width(fonts: dict, text: str, kind: str) -> float:
    return NSAttributedString.alloc().initWithString_attributes_(
        text, {NSFontAttributeName: fonts[kind]}).size().width


# ---- AppKit classes ---------------------------------------------------------------------------

class _BarPanel(NSPanel):
    """A panel that can never become the key or main window, so a click on it leaves the
    keyboard focus where it was."""

    def canBecomeKeyWindow(self):
        return False

    def canBecomeMainWindow(self):
        return False


class _BarView(NSView):
    """Holds the bar weakly: the bar owns the panel and the panel owns this view, so a strong
    link back would be a cycle through Objective-C that Python cannot collect."""

    def initWithBar_(self, bar):
        self = objc.super(_BarView, self).initWithFrame_(NSMakeRect(0, 0, bm.SLIVER_W, bm.SLIVER_H))
        if self is not None:
            self.bar_ref = weakref.ref(bar)
            self.area = None
        return self

    def bar(self):
        return self.bar_ref() if self.bar_ref is not None else None

    def isFlipped(self):
        return True   # y grows downwards, as bar_model's hit test expects

    def acceptsFirstMouse_(self, event):
        return True   # the first click acts; Sayso is never the active app

    def updateTrackingAreas(self):
        if self.area is not None:
            self.removeTrackingArea_(self.area)
        self.area = NSTrackingArea.alloc().initWithRect_options_owner_userInfo_(
            self.bounds(), NSTrackingMouseEnteredAndExited | NSTrackingActiveAlways
            | NSTrackingInVisibleRect, self, None)
        self.addTrackingArea_(self.area)
        objc.super(_BarView, self).updateTrackingAreas()

    def mouseEntered_(self, event):
        bar = self.bar()
        if bar is not None:
            bar.guarded(bar.set_hover, True)

    def mouseExited_(self, event):
        bar = self.bar()
        if bar is not None:
            bar.guarded(bar.look_for_pointer)

    def mouseDown_(self, event):
        bar = self.bar()
        if bar is not None:
            bar.guarded(bar.mouse_down)

    def mouseDragged_(self, event):
        bar = self.bar()
        if bar is not None:
            bar.guarded(bar.mouse_dragged)

    def mouseUp_(self, event):
        bar = self.bar()
        if bar is not None:
            point = self.convertPoint_fromView_(event.locationInWindow(), None)
            bar.guarded(bar.mouse_up, point.x, point.y)

    def rightMouseDown_(self, event):
        bar = self.bar()
        if bar is not None:
            bar.guarded(bar.right_click, event, self)

    def drawRect_(self, rect):
        bar = self.bar()
        if bar is not None:
            bar.guarded(bar.draw, self.bounds())

    def isAccessibilityElement(self):
        return True

    def accessibilityRole(self):
        return NSAccessibilityGroupRole

    def accessibilityLabel(self):
        bar = self.bar()
        return (bar.current.spoken if bar is not None else "") or bm.SPOKEN_RESTING

    def accessibilityCustomActions(self):
        bar = self.bar()
        return bar.accessibility_actions() if bar is not None else []


class _Call(NSObject):
    """A target for the timer, the context menu and the VoiceOver actions. It holds its method
    weakly (see `_BarView`), so a bar that is turned Off can go."""

    def initWithFn_(self, fn):
        self = objc.super(_Call, self).init()
        if self is not None:
            self.fn = weakref.WeakMethod(fn)
        return self

    def call(self) -> bool:
        fn = self.fn() if self.fn is not None else None
        if fn is None:
            return False
        fn()
        return True

    @objc.IBAction
    def fire_(self, sender):
        self.call()


class _BarAction(NSObject):
    """One of the bar's buttons as a VoiceOver action. Holds the bar weakly (see `_BarView`)."""

    def initWithBar_what_(self, bar, what):
        self = objc.super(_BarAction, self).init()
        if self is not None:
            self.bar_ref, self.what = weakref.ref(bar), what
        return self

    @objc.typedSelector(b"Z@:@")
    def perform_(self, sender):
        bar = self.bar_ref()
        if bar is None:
            return False
        bar.guarded(bar.do, self.what)
        return True


def _make_panel() -> "NSPanel":
    panel = _BarPanel.alloc().initWithContentRect_styleMask_backing_defer_(
        NSMakeRect(0, 0, bm.SLIVER_W, bm.SLIVER_H),
        NSWindowStyleMaskBorderless | NSWindowStyleMaskNonactivatingPanel,
        NSBackingStoreBuffered, True)
    panel.setFloatingPanel_(True)
    panel.setLevel_(BAR_LEVEL)
    panel.setOpaque_(False)
    panel.setBackgroundColor_(NSColor.clearColor())
    panel.setHasShadow_(True)
    panel.setHidesOnDeactivate_(False)
    panel.setBecomesKeyOnlyIfNeeded_(True)
    panel.setWorksWhenModal_(True)
    panel.setReleasedWhenClosed_(False)
    # Every Space, not in Mission Control or the window cycle, and no FullScreenAuxiliary: so
    # it is not drawn over an app in full screen.
    panel.setCollectionBehavior_(BEHAVIOUR)
    panel.setAnimationBehavior_(NSWindowAnimationBehaviorNone)   # our own animation, no zoom
    panel.setAccessibilityLabel_(bm.SPOKEN_RESTING)
    return panel


# ---- the bar ----------------------------------------------------------------------------------

class RecordingBar:
    def __init__(self, controller, *, on_use_original: Callable[[], None] | None = None) -> None:
        self.controller = controller
        cfg = controller.cfg.recording_bar
        self._fonts = _fonts()
        # Not a method: the model keeps it, and a method would tie the bar to its own model.
        self._measure = functools.partial(_width, self._fonts)
        self.model = bm.BarModel(cfg.show, app_name=pasted_in.name_of, measure=self._measure)
        self.edge = cfg.position
        self._cfg_position = cfg.position   # the setting as last synced
        self.meter = bm.LevelMeter()
        self.smoother = bm.LevelSmoother()
        # The Pasted state's Use Original button (shown when clean-up changed the words) calls
        # this: the controller's use_original. The panel never takes the keyboard focus, so the
        # click leaves the app the text went to in front.
        self.on_use_original = on_use_original
        self.current = bm.BarView()
        self.lay = bm.Layout(0.0, 0.0)
        self.panel = _make_panel()
        self.view = _BarView.alloc().initWithBar_(self)
        self.panel.setContentView_(self.view)
        self._shown = False
        self._frame: bm.Rect | None = None
        self._visible: bm.Rect | None = None   # the visible frame of the screen in use
        self._drag: dict | None = None
        self._pressed = 0.0     # when the last press of the mouse button began
        self._dropped = False   # a lost drag has been dropped, and its end may still be told
        self._tapped = None                      # the recorder the level meter is attached to
        self._timer = None
        self._interval: float | None = None
        self._ticker = _Call.alloc().initWithFn_(self.tick)
        self._hide_target = _Call.alloc().initWithFn_(self._hide_for_an_hour)
        self._a11y: list = []                    # the VoiceOver actions; they hold no bar
        self._a11y_for: list = []                # the buttons they are for
        self._t0 = time.monotonic()
        self._failed = False
        self._sharing: bool | None = None
        self.set_sharing(cfg.hide_from_screen_sharing)

    # ---- life ---------------------------------------------------------------------------------

    def start(self) -> None:
        self.tick()

    def close(self) -> None:
        self._schedule(None)
        self._detach_meter()
        self.meter.active = False
        self._shown = False
        self.panel.orderOut_(None)
        self._a11y, self._a11y_for = [], []

    def sync(self, cfg) -> None:
        """The recording_bar settings, as the controller has them now, and a look at the app
        (shell tick, 5 times a second). With no timer of its own running (hidden or at rest) this
        is how the bar sees a dictation start."""
        self.model.set_show(cfg.show)
        if cfg.position != self._cfg_position:
            # Changed in the settings file. A drag changes it too, and has already moved the bar.
            self._cfg_position = cfg.position
            if self._drag is None:
                self.edge = cfg.position
        self.set_sharing(cfg.hide_from_screen_sharing)
        if self._timer is None:
            self.tick()

    def set_sharing(self, hide: bool) -> None:
        if hide != self._sharing:
            self._sharing = hide
            self.panel.setSharingType_(NSWindowSharingNone if hide else NSWindowSharingReadOnly)

    def _schedule(self, interval: float | None) -> None:
        """Run the bar's own timer at `interval` seconds, or stop it (None)."""
        if interval == self._interval and (self._timer is not None) == (interval is not None):
            return
        if self._timer is not None:
            self._timer.invalidate()
            self._timer = None
        self._interval = interval
        if interval is None:
            return
        self._timer = NSTimer.timerWithTimeInterval_target_selector_userInfo_repeats_(
            interval, self._ticker, "fire:", None, True)
        self._timer.setTolerance_(interval / 4)
        # Common modes, so the bar keeps moving while a menu is open.
        NSRunLoop.currentRunLoop().addTimer_forMode_(self._timer, NSRunLoopCommonModes)

    # ---- the tick -----------------------------------------------------------------------------

    def guarded(self, fn: Callable, *args) -> None:
        """Run `fn` and keep any exception inside the bar: one line on stderr, the first time.
        Every way into the bar (its timer, the shell tick, the mouse, VoiceOver) goes through
        here, so a fault in the bar never reaches the run loop or the rest of the app."""
        try:
            fn(*args)
        except Exception as exc:  # noqa: BLE001 - a bar must never take the app down
            if not self._failed:
                self._failed = True
                print(f"recording bar: {type(exc).__name__}", file=sys.stderr, flush=True)

    def tick(self) -> None:
        self.guarded(self._tick)

    def _tick(self) -> None:
        self._end_a_lost_press()
        self.look_for_pointer()
        now = time.monotonic()
        inp = bm.read_input(self.controller)
        self._attach_meter()
        listening = inp.session == bm.SESSION_RECORDING
        if listening and not self.meter.active:
            self.smoother.reset()
            self.meter.reset()   # drop anything from before this recording
        self.meter.active = listening
        if listening:
            self.smoother.push(self.meter.take())
        self._render(self.model.update(inp, now))
        self._schedule(self.model.tick_interval(self.reduce_motion()))

    def _attach_meter(self) -> None:
        session = getattr(self.controller.engine, "session", None)
        recorder = getattr(session, "recorder", None) if session is not None else None
        if recorder is self._tapped:
            return
        self._detach_meter()
        if recorder is not None:
            try:
                recorder.level_tap = self.meter.feed
                self._tapped = recorder
            except Exception:  # noqa: BLE001 - a recorder without the hook: still bars, just still
                self._tapped = None

    def _detach_meter(self) -> None:
        recorder, self._tapped = self._tapped, None
        if recorder is not None and getattr(recorder, "level_tap", None) == self.meter.feed:
            try:
                recorder.level_tap = None
            except Exception:  # noqa: BLE001
                pass

    # ---- showing it ---------------------------------------------------------------------------

    @staticmethod
    def reduce_motion() -> bool:
        try:
            return bool(NSWorkspace.sharedWorkspace().accessibilityDisplayShouldReduceMotion())
        except Exception:  # noqa: BLE001
            return False

    def _text(self, text: str, kind: str, alpha: float = 1.0):
        return NSAttributedString.alloc().initWithString_attributes_(
            text, {NSFontAttributeName: self._fonts[kind],
                   NSForegroundColorAttributeName: _white(alpha)})

    def _screen_visible(self, repick: bool) -> bm.Rect:
        """The visible frame of the screen the pointer is on. Picked again only at rest and when
        the bar first appears, so a dictation's bar does not jump screens with the pointer; but
        also when the screen it was on is gone (unplugged mid-dictation) or has changed shape."""
        screens = list(NSScreen.screens() or [])
        if not screens:
            main = NSScreen.mainScreen()
            screens = [main] if main is not None else []
        if not screens:
            return self._visible or (0.0, 0.0, 1440.0, 900.0)
        visibles = [_rect(s.visibleFrame()) for s in screens]
        if self._visible is not None and not repick:
            kept = bm.same_screen(self._visible, visibles)
            if kept is not None:
                self._visible = visibles[kept]
                return self._visible
        pointer = NSEvent.mouseLocation()
        i = bm.screen_for_point((pointer.x, pointer.y), [_rect(s.frame()) for s in screens])
        self._visible = visibles[i]
        return self._visible

    def _render(self, view: bm.BarView) -> None:
        if not view.visible:
            # The last view stays drawn while the bar fades out; clicks are off from here.
            if self._shown:
                self._hide()
            return
        changed = view != self.current
        previous, self.current = self.current, view
        lay = bm.layout(view, self._measure)
        dragging = self._drag is not None and self._drag["moved"]
        if not dragging:
            repick = not self._shown or view.state == bm.RESTING
            before = self._visible
            visible = self._screen_visible(repick)
            frame = bm.bar_frame(self.edge, visible, lay)
            if not self._shown:
                self.lay = lay
                self._show(frame)
            elif frame != self._frame:
                growing = lay.width > self.lay.width or lay.height > self.lay.height
                self.lay = lay
                # On another screen now: go there at once, not in a slide across the gap.
                self._move(frame, 0.0 if visible != before else
                           bm.GROW_S if growing else bm.SHRINK_S)
            else:
                self.lay = lay
        else:
            self.lay = lay
        if changed:
            self.view.setNeedsDisplay_(True)
            self.panel.invalidateShadow()
            self.panel.setAccessibilityLabel_(view.spoken or bm.SPOKEN_RESTING)
            self._announce(bm.announcement(previous, view))
        elif view.wave or view.dots:
            self.view.setNeedsDisplay_(True)

    def _announce(self, text: str) -> None:
        if not text:
            return
        NSAccessibilityPostNotificationWithUserInfo(
            NSApplication.sharedApplication(), NSAccessibilityAnnouncementRequestedNotification,
            {NSAccessibilityAnnouncementKey: text,
             NSAccessibilityPriorityKey: NSAccessibilityPriorityHigh})

    def accessibility_actions(self) -> list:
        """The current buttons as NSAccessibilityCustomActions. The targets are kept here (an
        action holds its target weakly) and hold the bar weakly themselves."""
        buttons = bm.accessible_actions(self.current)
        if self._a11y_for != buttons:
            self._a11y_for, self._a11y = buttons, []
            for name, what in buttons:
                target = _BarAction.alloc().initWithBar_what_(self, what)
                action = NSAccessibilityCustomAction.alloc().initWithName_target_selector_(
                    name, target, "perform:")
                self._a11y.append((action, target))
        return [action for action, _target in self._a11y]

    def _animate(self, duration: float, change: Callable, done: Callable[[], None]) -> None:
        if duration <= 0 or self.reduce_motion():
            change(self.panel)
            done()
            return

        def group(context):
            context.setDuration_(duration)
            change(self.panel.animator())

        NSAnimationContext.runAnimationGroup_completionHandler_(group, done)

    def _show(self, frame: bm.Rect) -> None:
        self._shown = True
        self._frame = frame
        self.panel.setFrame_display_(NSMakeRect(*frame), False)
        if not self.reduce_motion():
            self.panel.setAlphaValue_(0.0)
        self.panel.orderFrontRegardless()   # shown, never made key, Sayso not activated
        self._animate(bm.GROW_S, lambda p: p.setAlphaValue_(1.0), lambda: None)

    def _move(self, frame: bm.Rect, duration: float) -> None:
        self._frame = frame
        self._animate(duration, lambda p: p.setFrame_display_(NSMakeRect(*frame), True),
                      lambda: self.panel.invalidateShadow())

    def _hide(self) -> None:
        self._shown = False

        def done() -> None:
            if not self._shown:   # not shown again while it faded
                self.panel.orderOut_(None)
                self.panel.setAlphaValue_(1.0)
                # Nothing it said stays behind, the name of an app least of all.
                self.current, self.lay = bm.BarView(), bm.Layout(0.0, 0.0)
                self.panel.setAccessibilityLabel_(bm.SPOKEN_RESTING)

        self._animate(bm.SHRINK_S, lambda p: p.setAlphaValue_(0.0), done)

    # ---- drawing ------------------------------------------------------------------------------

    def _pill(self) -> "NSColor":
        try:
            appearance = NSApplication.sharedApplication().effectiveAppearance()
            dark = appearance.bestMatchFromAppearancesWithNames_(
                [NSAppearanceNameAqua, NSAppearanceNameDarkAqua]) == NSAppearanceNameDarkAqua
        except Exception:  # noqa: BLE001
            dark = False
        return _rgba(*(PILL_DARK if dark else PILL_LIGHT))

    def draw(self, bounds) -> None:
        view = self.current
        w, h = bounds.size.width, bounds.size.height
        if view.shape == "sliver":
            self._draw_sliver(w, h)
        elif view.shape == "capsule":
            self._draw_capsule(view, w, h)

    def _draw_sliver(self, w: float, h: float) -> None:
        if h > bm.SLIVER_H + bm.SLIVER_PAD_TOP + 0.5:
            # Still shrinking from the capsule: an empty capsule that gets smaller, then this.
            self._pill().set()
            _round_rect(0.5, 0.5, w - 1, h - 1, (h - 1) / 2).fill()
            return
        # Nearly clear, not clear: a fully clear pixel lets the click through to the window
        # below, and the margin above the sliver is there to be clicked.
        NSColor.colorWithWhite_alpha_(0.0, 0.01).set()
        NSBezierPath.fillRect_(NSMakeRect(0, 0, w, h))
        x, y = (w - bm.SLIVER_W) / 2, h - bm.SLIVER_H
        path = _round_rect(x + 0.25, y + 0.25, bm.SLIVER_W - 0.5, bm.SLIVER_H - 0.5,
                           (bm.SLIVER_H - 0.5) / 2)
        self._pill().set()
        path.fill()
        _white(0.08).set()   # the same faint ring as the capsule
        path.setLineWidth_(0.5)
        path.stroke()
        dots, d, gap = 5, 3.0, 4.0
        left = x + (bm.SLIVER_W - (dots * d + (dots - 1) * gap)) / 2
        _white(0.55).set()
        for i in range(dots):
            _round_rect(left + i * (d + gap), y + (bm.SLIVER_H - d) / 2, d, d, d / 2).fill()

    def _draw_capsule(self, view: bm.BarView, w: float, h: float) -> None:
        path = _round_rect(0.5, 0.5, w - 1, h - 1, (h - 1) / 2)
        self._pill().set()
        path.fill()
        _white(0.08).set()
        path.setLineWidth_(0.5)
        path.stroke()
        if w < self.lay.width - 1 or h < self.lay.height - 1:
            return   # still growing: the contents arrive at full size
        mid = h / 2
        reduce = self.reduce_motion()
        for p in self.lay.pieces:
            if p.kind == "cancel":
                _white(0.16).set()
                _oval(p.x, mid - bm.CANCEL_D / 2, bm.CANCEL_D).fill()
                self._draw_text("×", "cancel", p.x + bm.CANCEL_D / 2, mid, centre=True)
            elif p.kind == "lamp":
                _hex(view.lamp).set()
                _oval(p.x, mid - bm.LAMP_D / 2, bm.LAMP_D).fill()
            elif p.kind == "wave":
                if reduce:
                    # Still bars; their brightness still follows the voice, so a silent
                    # microphone shows without anything moving.
                    heights, alpha = bm.still_heights(), 0.45 + 0.47 * self.smoother.level
                else:
                    heights, alpha = self.smoother.heights(), 0.92
                _white(alpha).set()
                for i, bh in enumerate(heights):
                    bx = p.x + i * (bm.WAVE_BAR_W + bm.WAVE_GAP)
                    _round_rect(bx, mid - bh / 2, bm.WAVE_BAR_W, bh, bm.WAVE_BAR_W / 2).fill()
            elif p.kind == "dots":
                t = time.monotonic() - self._t0
                for i in range(3):
                    _white(bm.dot_alpha(t, i, reduce)).set()
                    _oval(p.x + i * (bm.DOT_D + bm.DOT_GAP), mid - bm.DOT_D / 2, bm.DOT_D).fill()
            elif p.kind == "label":
                self._draw_text(p.text, "label", p.x, mid)
            elif p.kind == "meta":
                self._draw_text(p.text, "meta", p.x, mid, alpha=0.62)
            elif p.kind == "action":
                _white(0.16).set()
                _round_rect(p.x, mid - bm.ACTION_H / 2, p.width, bm.ACTION_H,
                            bm.ACTION_H / 2).fill()
                self._draw_text(p.text, "action", p.x + p.width / 2, mid, centre=True)

    def _draw_text(self, text: str, kind: str, x: float, mid: float, *, alpha: float = 1.0,
                   centre: bool = False) -> None:
        s = self._text(text, kind, alpha)
        size = s.size()
        left = x - size.width / 2 if centre else x
        s.drawAtPoint_((left, mid - size.height / 2))

    # ---- the pointer --------------------------------------------------------------------------

    def set_hover(self, on: bool) -> None:
        if self.model.hover != on:
            self.model.hover = on
            self._render(self.model.view(time.monotonic()))

    def look_for_pointer(self) -> None:
        """The pointer may have left the bar. Asked when macOS says so and with every tick, and the
        pointer itself decides: while the bar changes its size, macOS says "gone" and "over it" in
        turn under a pointer that has not moved, and the bar flickered.

        Not during a press: while the bar is dragged it is not where it last went, and a click has to
        find the button it was aimed at."""
        if self.model.hover and self._drag is None and self._frame is not None:
            at = NSEvent.mouseLocation()
            if not bm.over(self._frame, (at.x, at.y)):
                self.set_hover(False)

    def mouse_down(self) -> None:
        start = NSEvent.mouseLocation()
        origin = self.panel.frame().origin
        self._dropped = False
        self._pressed = time.monotonic()
        self._drag = {"start": (start.x, start.y), "origin": (origin.x, origin.y), "moved": False,
                      "up": 0}

    def mouse_dragged(self) -> None:
        d = self._drag
        if d is None:
            return
        now = NSEvent.mouseLocation()
        dx, dy = now.x - d["start"][0], now.y - d["start"][1]
        if not d["moved"] and math.hypot(dx, dy) < bm.DRAG_SLOP:
            return
        d["moved"] = True
        self.panel.setFrameOrigin_((d["origin"][0] + dx, d["origin"][1] + dy))

    def mouse_up(self, x: float, y: float) -> None:
        d, self._drag = self._drag, None
        if not self._shown:
            return   # fading out: what it still shows is no longer true
        if d is not None and d["moved"]:
            self._drop()
        elif not self._dropped:
            self._click(x, y)

    def _end_a_lost_press(self) -> None:
        """macOS says when a press ends (`mouse_up`). Were that ever lost, the bar would stay as it is
        for good. So a press is over once the button has been up in every tick for half a second;
        before that the message can still be on its way. Ticks are counted and not the clock, so a
        standstill of the app counts once and the message has time to arrive. A bar that was dragged is
        dropped where it is. Nothing counts as a click, and a message that comes later still does not
        make a click out of a drag."""
        d = self._drag
        if d is None:
            return
        up = not NSEvent.pressedMouseButtons() & 1
        d["up"] = d["up"] + (self._interval or bm.APP_TICK_S) if up else 0
        if d["up"] > LOST_AFTER_S:
            self._drag, self._dropped = None, d["moved"]
            if d["moved"] and self._shown:
                self._drop()

    def _drop(self) -> None:
        """A drag ended: snap to the centre, or the left or right side, of the bottom of the
        screen it was dropped on, and remember which."""
        frame = self.panel.frame()
        screen = self.panel.screen() or NSScreen.mainScreen()
        visible = _rect(screen.visibleFrame()) if screen is not None else self._screen_visible(True)
        self._visible = visible
        self.edge = bm.snap_edge(frame.origin.x + frame.size.width / 2, visible)
        self.controller.set_bar_position(self.edge)
        self._move(bm.bar_frame(self.edge, visible, self.lay), bm.SHRINK_S)

    def _click(self, x: float, y: float) -> None:
        what = bm.click(self.current, bm.hit(self.lay, x, y))
        if self.model.takes(what, self._pressed):   # VoiceOver names a button, so it need not ask
            self.do(what)

    def do(self, what: str) -> None:
        """Carry out a click (or the same VoiceOver action): one of bar_model's CLICK_ values."""
        remote = bm.hotkey_remote(self.controller)
        if what == bm.CLICK_FIX and self.model.fix_action:
            self.controller.handle(ACT_FIX_PREFIX + self.model.fix_action)
        elif what == bm.CLICK_USE_ORIGINAL and self.on_use_original is not None:
            self.on_use_original()
        elif remote is not None:
            if what == bm.CLICK_START:
                remote.start_hands_free()
                self._schedule(bm.SLOW_TICK_S)   # look again soon, not at the next shell tick
            elif what == bm.CLICK_CANCEL:
                remote.cancel()
            elif what == bm.CLICK_FINISH:
                remote.finish()

    def right_click(self, event, view) -> None:
        if self.model.state != bm.RESTING or not self._shown:
            return
        menu = NSMenu.alloc().init()
        item = NSMenuItem.alloc().initWithTitle_action_keyEquivalent_(bm.HIDE_FOR_AN_HOUR,
                                                                      "fire:", "")
        item.setTarget_(self._hide_target)
        menu.addItem_(item)
        NSMenu.popUpContextMenu_withEvent_forView_(menu, event, view)

    def _hide_for_an_hour(self) -> None:
        self.guarded(self._hide_now)

    def _hide_now(self) -> None:
        self.model.hide_for_an_hour(time.monotonic())
        self._render(self.model.view(time.monotonic()))


# ---- the build check --------------------------------------------------------------------------

def build_for_selftest(controller) -> list[str]:
    """Make the bar's panel and draw every state into an offscreen bitmap, showing nothing and
    starting no timer. Returns problems; empty means fine."""
    problems: list[str] = []
    bar = RecordingBar(controller)
    panel = bar.panel
    if panel.canBecomeKeyWindow() or panel.canBecomeMainWindow():
        problems.append("the recording bar could take the keyboard focus")
    if not panel.styleMask() & NSWindowStyleMaskNonactivatingPanel:
        problems.append("the recording bar would activate Sayso")
    behaviour = panel.collectionBehavior()
    if not behaviour & NSWindowCollectionBehaviorCanJoinAllSpaces:
        problems.append("the recording bar does not join every Space")
    if behaviour & NSWindowCollectionBehaviorFullScreenAuxiliary:
        problems.append("the recording bar would show over full-screen apps")
    if panel.level() >= NSDockWindowLevel:
        problems.append("the recording bar would cover the Dock")
    for view in bm.sample_views():
        lay = bm.layout(view, bar._measure)
        if not view.visible or lay.width <= 0:
            problems.append(f"the recording bar has no size in state {view.state}")
            continue
        bar.current, bar.lay = view, lay
        panel.setContentSize_((lay.width, lay.height))
        bounds = bar.view.bounds()
        rep = bar.view.bitmapImageRepForCachingDisplayInRect_(bounds)
        if rep is None:
            problems.append(f"the recording bar could not draw state {view.state}")
            continue
        bar.view.cacheDisplayInRect_toBitmapImageRep_(bounds, rep)
        if len(bar.accessibility_actions()) != len(bm.accessible_actions(view)):
            problems.append(f"the recording bar's VoiceOver actions are wrong in state {view.state}")
    if panel.isVisible():
        problems.append("the recording bar was shown during the build check")
    bar.close()
    # Turning the bar Off must let it go: nothing on the Objective-C side may hold it.
    gone = weakref.ref(bar)
    del bar
    gc.collect()
    if gone() is not None:
        problems.append("the recording bar is kept alive after it is closed")
    return problems
