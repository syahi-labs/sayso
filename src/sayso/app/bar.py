"""The recording bar's AppKit side: a small dark capsule at the bottom of the screen the pointer is
on. `bar_model` decides what it shows, how big it is and where it sits; this module only draws
that and turns clicks into calls.

Rules it keeps, the same as `ui.py`:
* Made and touched on the main thread only. Its own timer runs there: about 30 times a second
  while the bars or the dots move, 10 times a second otherwise. The audio thread only ever
  writes one float (`bar_model.LevelMeter`); clicks only queue work on the hotkey layer's
  dispatcher (`hotkey.HotkeyRemote`), so nothing here waits for the microphone.
* The panel never takes the keyboard focus and never activates Sayso: the text you are typing
  into keeps it. It joins every Space, stays out of full-screen apps, and can be left out of
  screen sharing.
* Building is separate from showing. `RecordingBar(...)` makes the panel and shows nothing;
  `start()` begins the ticks. `build_for_selftest` draws every state into an offscreen bitmap.
* With the setting Off there is no bar at all: no panel, no timer, no level meter."""
from __future__ import annotations

import math
import sys
import time
from typing import Callable

import objc
from AppKit import (NSAccessibilityGroupRole, NSAnimationContext, NSAppearanceNameAqua,
                    NSAppearanceNameDarkAqua, NSApplication, NSAttributedString,
                    NSBackingStoreBuffered, NSBezierPath, NSColor, NSEvent, NSFont,
                    NSFontAttributeName, NSFontWeightMedium, NSFontWeightRegular,
                    NSFontWeightSemibold, NSForegroundColorAttributeName, NSMakeRect, NSMenu,
                    NSMenuItem, NSPanel, NSScreen, NSStatusWindowLevel, NSTimer,
                    NSTrackingActiveAlways, NSTrackingArea, NSTrackingInVisibleRect,
                    NSTrackingMouseEnteredAndExited, NSView,
                    NSWindowCollectionBehaviorCanJoinAllSpaces,
                    NSWindowCollectionBehaviorFullScreenAuxiliary,
                    NSWindowCollectionBehaviorFullScreenNone,
                    NSWindowCollectionBehaviorIgnoresCycle, NSWindowCollectionBehaviorStationary,
                    NSWindowSharingNone, NSWindowSharingReadOnly, NSWindowStyleMaskBorderless,
                    NSWindowStyleMaskNonactivatingPanel, NSWorkspace)
from Foundation import NSObject, NSRunLoop, NSRunLoopCommonModes

from . import bar_model as bm
from .menu_model import ACT_FIX_PREFIX

# The capsule on a light and on a dark desktop, and the white of everything on it.
PILL_LIGHT = (23, 24, 30, 0.92)
PILL_DARK = (44, 46, 58, 0.94)
BEHAVIOUR = (NSWindowCollectionBehaviorCanJoinAllSpaces | NSWindowCollectionBehaviorStationary
             | NSWindowCollectionBehaviorIgnoresCycle | NSWindowCollectionBehaviorFullScreenNone)
ANIMATION_BEHAVIOR_NONE = 2   # NSWindowAnimationBehaviorNone: our own animation, no zoom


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


# ---- AppKit classes ---------------------------------------------------------------------------

class _BarPanel(NSPanel):
    """A panel that can never become the key or main window, so a click on it leaves the
    keyboard focus where it was."""

    def canBecomeKeyWindow(self):
        return False

    def canBecomeMainWindow(self):
        return False


class _BarView(NSView):
    def initWithBar_(self, bar):
        self = objc.super(_BarView, self).initWithFrame_(NSMakeRect(0, 0, bm.SLIVER_W, bm.SLIVER_H))
        if self is not None:
            self.bar = bar
            self.area = None
        return self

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
        self.bar.set_hover(True)

    def mouseExited_(self, event):
        self.bar.set_hover(False)

    def mouseDown_(self, event):
        self.bar.mouse_down()

    def mouseDragged_(self, event):
        self.bar.mouse_dragged()

    def mouseUp_(self, event):
        point = self.convertPoint_fromView_(event.locationInWindow(), None)
        self.bar.mouse_up(point.x, point.y)

    def rightMouseDown_(self, event):
        self.bar.right_click(event, self)

    def drawRect_(self, rect):
        self.bar.draw(self.bounds())

    def isAccessibilityElement(self):
        return True

    def accessibilityRole(self):
        return NSAccessibilityGroupRole

    def accessibilityLabel(self):
        return self.bar.current.spoken or bm.SPOKEN_RESTING


class _Call(NSObject):
    """A target for the timer and the context menu. Held by the bar for as long as it lives."""

    def initWithFn_(self, fn):
        self = objc.super(_Call, self).init()
        if self is not None:
            self.fn = fn
        return self

    @objc.IBAction
    def fire_(self, sender):
        self.fn()


def _make_panel() -> "NSPanel":
    panel = _BarPanel.alloc().initWithContentRect_styleMask_backing_defer_(
        NSMakeRect(0, 0, bm.SLIVER_W, bm.SLIVER_H),
        NSWindowStyleMaskBorderless | NSWindowStyleMaskNonactivatingPanel,
        NSBackingStoreBuffered, True)
    panel.setFloatingPanel_(True)
    panel.setLevel_(NSStatusWindowLevel)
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
    panel.setAnimationBehavior_(ANIMATION_BEHAVIOR_NONE)
    panel.setAccessibilityLabel_(bm.SPOKEN_RESTING)
    return panel


# ---- the bar ----------------------------------------------------------------------------------

class RecordingBar:
    def __init__(self, controller, *, on_use_original: Callable[[], None] | None = None) -> None:
        self.controller = controller
        cfg = controller.cfg.recording_bar
        self.model = bm.BarModel(cfg.show)
        self.edge = cfg.position
        self.meter = bm.LevelMeter()
        self.smoother = bm.LevelSmoother()
        # Use Original ships in a later change; the Pasted state shows its button only when
        # bar_model.SHOW_USE_ORIGINAL is on, and a click calls this.
        self.on_use_original = on_use_original
        self.current = bm.BarView()
        self.lay = bm.Layout(0.0, 0.0)
        self.panel = _make_panel()
        self.view = _BarView.alloc().initWithBar_(self)
        self.panel.setContentView_(self.view)
        self._fonts = {
            "label": NSFont.systemFontOfSize_weight_(13, NSFontWeightMedium),
            "meta": NSFont.monospacedDigitSystemFontOfSize_weight_(13, NSFontWeightRegular),
            "action": NSFont.systemFontOfSize_weight_(12, NSFontWeightSemibold),
            "cancel": NSFont.systemFontOfSize_weight_(15, NSFontWeightSemibold),
        }
        self._shown = False
        self._frame: bm.Rect | None = None
        self._visible: bm.Rect | None = None   # the visible frame of the screen in use
        self._drag: dict | None = None
        self._tapped = None                      # the recorder the level meter is attached to
        self._timer = None
        self._fast: bool | None = None
        self._ticker = _Call.alloc().initWithFn_(self.tick)
        self._hide_target = _Call.alloc().initWithFn_(self._hide_for_an_hour)
        self._t0 = time.monotonic()
        self._failed = False
        self._sharing: bool | None = None
        self.set_sharing(cfg.hide_from_screen_sharing)

    # ---- life ---------------------------------------------------------------------------------

    def start(self) -> None:
        self._schedule(False)
        self.tick()

    def close(self) -> None:
        if self._timer is not None:
            self._timer.invalidate()
            self._timer = None
        self._detach_meter()
        self.meter.active = False
        self._shown = False
        self.panel.orderOut_(None)

    def sync(self, cfg) -> None:
        """The recording_bar settings, as the controller has them now (shell tick)."""
        self.model.set_show(cfg.show)
        if cfg.position != self.edge and self._drag is None:
            self.edge = cfg.position
        self.set_sharing(cfg.hide_from_screen_sharing)

    def set_sharing(self, hide: bool) -> None:
        if hide != self._sharing:
            self._sharing = hide
            self.panel.setSharingType_(NSWindowSharingNone if hide else NSWindowSharingReadOnly)

    def _schedule(self, fast: bool) -> None:
        if self._timer is not None and fast == self._fast:
            return
        if self._timer is not None:
            self._timer.invalidate()
        self._fast = fast
        interval = bm.FAST_TICK_S if fast else bm.IDLE_TICK_S
        self._timer = NSTimer.timerWithTimeInterval_target_selector_userInfo_repeats_(
            interval, self._ticker, "fire:", None, True)
        self._timer.setTolerance_(interval / 4)
        # Common modes, so the bar keeps moving while a menu is open.
        NSRunLoop.currentRunLoop().addTimer_forMode_(self._timer, NSRunLoopCommonModes)

    # ---- the tick -----------------------------------------------------------------------------

    def tick(self) -> None:
        try:
            self._tick()
        except Exception as exc:  # noqa: BLE001 - a bar must never take the app down
            if not self._failed:
                self._failed = True
                print(f"recording bar: {type(exc).__name__}", file=sys.stderr, flush=True)

    def _tick(self) -> None:
        now = time.monotonic()
        inp = bm.read_input(self.controller)
        self._attach_meter()
        listening = inp.session == bm.SESSION_RECORDING
        if listening and not self.meter.active:
            self.smoother.reset()
            self.meter.take()   # drop anything from before this recording
        self.meter.active = listening
        if listening:
            self.smoother.push(self.meter.take())
        self._render(self.model.update(inp, now))
        self._schedule(self.model.wants_fast_ticks())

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

    def _measure(self, text: str, kind: str) -> float:
        return self._text(text, kind).size().width

    def _text(self, text: str, kind: str, alpha: float = 1.0):
        return NSAttributedString.alloc().initWithString_attributes_(
            text, {NSFontAttributeName: self._fonts[kind],
                   NSForegroundColorAttributeName: _white(alpha)})

    def _screen_visible(self, repick: bool) -> bm.Rect:
        """The visible frame of the screen the pointer is on. Picked again only at rest and when
        the bar first appears, so a dictation's bar does not jump screens with the pointer."""
        if self._visible is not None and not repick:
            return self._visible
        screens = list(NSScreen.screens() or [])
        if not screens:
            main = NSScreen.mainScreen()
            screens = [main] if main is not None else []
        if not screens:
            return self._visible or (0.0, 0.0, 1440.0, 900.0)
        pointer = NSEvent.mouseLocation()
        i = bm.screen_for_point((pointer.x, pointer.y), [_rect(s.frame()) for s in screens])
        self._visible = _rect(screens[i].visibleFrame())
        return self._visible

    def _render(self, view: bm.BarView) -> None:
        if not view.visible:
            # The last view stays drawn while the bar fades out; clicks are off from here.
            if self._shown:
                self._hide()
            return
        changed = view != self.current
        self.current = view
        lay = bm.layout(view, self._measure)
        dragging = self._drag is not None and self._drag["moved"]
        if not dragging:
            repick = not self._shown or view.state == bm.RESTING
            frame = bm.bar_frame(self.edge, self._screen_visible(repick), lay)
            if not self._shown:
                self.lay = lay
                self._show(frame)
            elif frame != self._frame:
                growing = lay.width > self.lay.width or lay.height > self.lay.height
                self.lay = lay
                self._move(frame, bm.GROW_S if growing else bm.SHRINK_S)
            else:
                self.lay = lay
        else:
            self.lay = lay
        if changed:
            self.view.setNeedsDisplay_(True)
            self.panel.invalidateShadow()
            self.panel.setAccessibilityLabel_(view.spoken or bm.SPOKEN_RESTING)
        elif view.wave or view.dots:
            self.view.setNeedsDisplay_(True)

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
        self._pill().set()
        _round_rect(x, y, bm.SLIVER_W, bm.SLIVER_H, bm.SLIVER_H / 2).fill()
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

    def mouse_down(self) -> None:
        start = NSEvent.mouseLocation()
        origin = self.panel.frame().origin
        self._drag = {"start": (start.x, start.y), "origin": (origin.x, origin.y), "moved": False}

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
        else:
            self._click(x, y)

    def _drop(self) -> None:
        """A drag ended: snap to the bottom centre, or the left or right side, of the screen it
        was dropped on, and remember which."""
        frame = self.panel.frame()
        screen = self.panel.screen() or NSScreen.mainScreen()
        visible = _rect(screen.visibleFrame()) if screen is not None else self._screen_visible(True)
        self._visible = visible
        self.edge = bm.snap_edge(frame.origin.x + frame.size.width / 2, visible)
        self.controller.set_bar_position(self.edge)
        self._move(bm.bar_frame(self.edge, visible, self.lay), bm.SHRINK_S)

    def _click(self, x: float, y: float) -> None:
        what = bm.click(self.current, bm.hit(self.lay, x, y))
        remote = bm.hotkey_remote(self.controller)
        if what == bm.CLICK_FIX and self.model.fix_action:
            self.controller.handle(ACT_FIX_PREFIX + self.model.fix_action)
        elif what == bm.CLICK_USE_ORIGINAL and self.on_use_original is not None:
            self.on_use_original()
        elif remote is not None:
            if what == bm.CLICK_START:
                remote.start_hands_free()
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
    if panel.isVisible():
        problems.append("the recording bar was shown during the build check")
    bar.close()
    return problems
