"""The Sayso window in AppKit: a sidebar (History, Dictionary, Styles, Settings) and a scrolling
page. It decides nothing: it draws what `Home` hands it and sends every click to `Home.act`.

Native views, not a web page: VoiceOver, keyboard navigation (Tab, and Command-1 to Command-4 for
the pages), dark mode and the system text size come from AppKit itself, there is no web engine to
lock down and no new dependency. Made on the main thread only. Building it shows nothing, so the
build check can make it with nobody at the keyboard."""
from __future__ import annotations

from typing import Callable

import objc
from AppKit import (NSAlert, NSAlertFirstButtonReturn, NSApplication, NSAttributedString,
                    NSBackingStoreBuffered, NSBox, NSButton, NSColor, NSFileManager, NSFont,
                    NSFontAttributeName, NSForegroundColorAttributeName, NSMakeRect,
                    NSMutableParagraphStyle, NSParagraphStyleAttributeName, NSPopUpButton,
                    NSScrollView, NSSearchField, NSSegmentedControl, NSStackView, NSSwitch,
                    NSTextField, NSTextTab, NSView, NSVisualEffectView, NSWindow,
                    NSWindowStyleMaskClosable, NSWindowStyleMaskMiniaturizable,
                    NSWindowStyleMaskResizable, NSWindowStyleMaskTitled, NSWorkspace)
from Foundation import NSObject

from . import model as m, text as t
from .history_list import HistoryList, items_of
from .home import Home

WIDTH, HEIGHT = 1040, 700
# Wide enough for the longest setting row (two pop-ups under its words) and a Dictionary row,
# with the text wrapping, never cut.
MIN_WIDTH, MIN_HEIGHT = 900, 520
TOP_INSET = 28             # the sidebar and the page start at the same height
WORD_MIN_WIDTH = 160
ORIGIN_WIDTH = 170
SIDEBAR_WIDTH = 232
PAGE_INSET = 36
AUTOSAVE_NAME = "Sayso Home"
COMMAND = 1 << 20          # NSEventModifierFlagCommand
WEIGHT_MEDIUM, WEIGHT_SEMIBOLD, WEIGHT_BOLD = 0.23, 0.3, 0.4


# ---- small pieces -------------------------------------------------------------------------------

class _HomeAction(NSObject):
    """A target for one control. Controls keep their target weakly, so the window holds these."""

    def initWithFn_(self, fn):
        self = objc.super(_HomeAction, self).init()
        if self is not None:
            self.fn = fn
        return self

    @objc.IBAction
    def fire_(self, sender):
        self.fn(sender)


class _HomeFlipped(NSView):
    """A document view that starts at the top, as a page does."""

    def isFlipped(self):
        return True


class _HomePane(NSView):
    """The History page's backing view: the text background colour, worked out again whenever
    the appearance changes (Light, Dark, or Auto at sunset). A layer colour is fixed when it is
    made, so it is set here each time rather than once."""

    def isFlipped(self):
        return True

    def wantsUpdateLayer(self):
        return True

    def updateLayer(self):
        self.paint()

    def viewDidChangeEffectiveAppearance(self):
        objc.super(_HomePane, self).viewDidChangeEffectiveAppearance()
        self.paint()
        self.setNeedsDisplay_(True)

    def paint(self):
        layer = self.layer()
        if layer is None:
            return
        colour = []
        self.effectiveAppearance().performAsCurrentDrawingAppearance_(
            lambda: colour.append(NSColor.textBackgroundColor().CGColor()))
        layer.setBackgroundColor_(colour[0])


class _HomeWrapLabel(NSTextField):
    """A wrapping label that wraps to whatever width the layout gives it."""

    def layout(self):
        objc.super(_HomeWrapLabel, self).layout()
        # AppKit measures the text by the alignment rect, which is 4 points narrower than the
        # frame. Given the frame's width, a text that just needed one more line lost it.
        width = self.alignmentRectForFrame_(self.frame()).size.width
        if width > 0 and self.preferredMaxLayoutWidth() != width:
            self.setPreferredMaxLayoutWidth_(width)
            self.invalidateIntrinsicContentSize()


def _font(size: float, weight: float = 0.0):
    return NSFont.systemFontOfSize_weight_(size, weight)


def _label(text: str, size: float = 13.0, weight: float = 0.0, *, secondary: bool = False,
           wrap: bool = False, selectable: bool = False, color=None, truncate: bool = False):
    """A label. `wrap` wraps to the width it is given; `truncate` keeps one line and ends a text
    that does not fit with "…", with the whole text as its tooltip."""
    label = _HomeWrapLabel.wrappingLabelWithString_(text) if wrap else NSTextField.labelWithString_(text)
    if truncate:
        label.setLineBreakMode_(4)                       # by truncating the tail
        label.setContentCompressionResistancePriority_forOrientation_(250, 0)
        label.setToolTip_(text)
    label.setFont_(_font(size, weight))
    if color is not None:
        label.setTextColor_(color)
    elif secondary:
        label.setTextColor_(NSColor.secondaryLabelColor())
    label.setSelectable_(selectable)
    if wrap:
        label.setContentCompressionResistancePriority_forOrientation_(250, 0)
    return label


def _stack(views=(), *, vertical: bool = True, spacing: float = 8.0, align: int | None = None):
    stack = NSStackView.stackViewWithViews_(list(views))
    stack.setOrientation_(1 if vertical else 0)
    stack.setSpacing_(spacing)
    stack.setAlignment_(align if align is not None else (5 if vertical else 10))  # leading / centre Y
    stack.setTranslatesAutoresizingMaskIntoConstraints_(False)
    return stack


def _fill(stack, view, inset: float = 0.0) -> None:
    """Add `view` to a vertical stack at the stack's full width."""
    stack.addArrangedSubview_(view)
    view.leadingAnchor().constraintEqualToAnchor_constant_(stack.leadingAnchor(), inset).setActive_(True)
    view.trailingAnchor().constraintEqualToAnchor_constant_(stack.trailingAnchor(), -inset).setActive_(True)


def _pin(view, to, top=0.0, left=0.0, bottom=0.0, right=0.0) -> None:
    view.setTranslatesAutoresizingMaskIntoConstraints_(False)
    view.topAnchor().constraintEqualToAnchor_constant_(to.topAnchor(), top).setActive_(True)
    view.leadingAnchor().constraintEqualToAnchor_constant_(to.leadingAnchor(), left).setActive_(True)
    view.bottomAnchor().constraintEqualToAnchor_constant_(to.bottomAnchor(), -bottom).setActive_(True)
    view.trailingAnchor().constraintEqualToAnchor_constant_(to.trailingAnchor(), -right).setActive_(True)


def _spacer():
    """Takes the spare room in a row, so what follows it sits at the right edge."""
    view = NSView.alloc().initWithFrame_(NSMakeRect(0, 0, 1, 1))
    view.setTranslatesAutoresizingMaskIntoConstraints_(False)
    view.setContentHuggingPriority_forOrientation_(1, 0)
    view.setContentCompressionResistancePriority_forOrientation_(1, 0)
    view.widthAnchor().constraintGreaterThanOrEqualToConstant_(0).setActive_(True)
    return view


def _width(view, width: float) -> None:
    view.widthAnchor().constraintEqualToConstant_(width).setActive_(True)


def _card(content, *, fill=None, border=None, radius: float = 12.0, pad=(18.0, 16.0)):
    """A rounded box around `content`."""
    box = NSBox.alloc().initWithFrame_(NSMakeRect(0, 0, 100, 40))
    box.setBoxType_(4)                 # custom
    box.setTitlePosition_(0)           # no title
    box.setCornerRadius_(radius)
    box.setFillColor_(fill if fill is not None else NSColor.windowBackgroundColor())
    if border is not None:
        box.setBorderColor_(border)
        box.setBorderWidth_(1.0)
    else:
        box.setBorderWidth_(0.0)
    box.setContentViewMargins_((0, 0))
    box.setTranslatesAutoresizingMaskIntoConstraints_(False)
    inner = box.contentView()
    inner.addSubview_(content)
    _pin(content, inner, pad[1], pad[0], pad[1], pad[0])
    return box


class _HomeWindowDelegate(NSObject):
    def windowWillClose_(self, note):
        owner = getattr(self, "owner", None)
        if owner is not None:
            owner.closed()


class AppNames:
    """The name of an app from its bundle id, as Finder shows it; the id when it is not here."""

    def __init__(self) -> None:
        self._names: dict[str, str] = {}

    def __call__(self, bundle: str) -> str:
        if bundle not in self._names:
            name = bundle
            try:
                url = NSWorkspace.sharedWorkspace().URLForApplicationWithBundleIdentifier_(bundle)
                if url is not None:
                    shown = str(NSFileManager.defaultManager().displayNameAtPath_(url.path()))
                    name = shown[:-4] if shown.endswith(".app") else shown
            except Exception:  # noqa: BLE001 - the id is a fine fallback
                pass
            self._names[bundle] = name or bundle
        return self._names[bundle]


def _red(title: str):
    return NSAttributedString.alloc().initWithString_attributes_(
        title, {NSForegroundColorAttributeName: NSColor.systemRedColor()})


# ---- the window ---------------------------------------------------------------------------------

class HomeWindow:
    def __init__(self, controller, home: Home | None = None, *, autosave: bool = True) -> None:
        """`autosave` False keeps the window's place out of the preferences (the build check)."""
        self.controller = controller
        self.home = home or Home(controller)
        self.home.on_change = self.reload
        self.home.hide_app = lambda: NSApplication.sharedApplication().hide_(None)
        self.home.app_name = AppNames()
        self._keep: list = []
        self._page_keep: list = []
        self.tab = t.TAB_HISTORY
        self._drawn = None
        self._head = None
        self._stats_labels: tuple = ()
        self._stats_values: list = []
        self.window = NSWindow.alloc().initWithContentRect_styleMask_backing_defer_(
            NSMakeRect(0, 0, WIDTH, HEIGHT),
            NSWindowStyleMaskTitled | NSWindowStyleMaskClosable | NSWindowStyleMaskMiniaturizable
            | NSWindowStyleMaskResizable, NSBackingStoreBuffered, True)
        self.window.setTitle_(t.WINDOW_TITLE)
        self.window.setReleasedWhenClosed_(False)
        self.window.setContentMinSize_((MIN_WIDTH, MIN_HEIGHT))
        self.window.center()
        if autosave:   # macOS keeps the size and place in Sayso's preferences for next time
            self.window.setFrameAutosaveName_(AUTOSAVE_NAME)
        self._delegate = _HomeWindowDelegate.alloc().init()
        self._delegate.owner = self
        self.window.setDelegate_(self._delegate)
        self._build()
        self.reload()

    def _target(self, fn: Callable, *, page: bool = True):
        target = _HomeAction.alloc().initWithFn_(fn)
        (self._page_keep if page else self._keep).append(target)
        return target

    def _button(self, title: str, fn: Callable[[], None], *, page: bool = True, red: bool = False,
                label: str = ""):
        button = NSButton.buttonWithTitle_target_action_(title, self._target(lambda _s: fn(), page=page),
                                                         "fire:")
        if red:
            button.setAttributedTitle_(_red(title))
        if label:
            button.setAccessibilityLabel_(label)
        return button

    def _act(self, action: str, value=None) -> None:
        self.home.act(action, value)

    def _set(self, action: str, value=None) -> None:
        """From a pop-up, switch or segmented control: the control has already moved, so the page
        is redrawn whatever happens, and it shows the value that really applies (a refused or
        failed change puts it back)."""
        self._drawn = None
        if not self.home.act(action, value):
            self.reload()

    # ---- frame ------------------------------------------------------------------------------------

    def _build(self) -> None:
        root = NSView.alloc().initWithFrame_(NSMakeRect(0, 0, WIDTH, HEIGHT))
        self.window.setContentView_(root)

        side = NSVisualEffectView.alloc().initWithFrame_(NSMakeRect(0, 0, SIDEBAR_WIDTH, HEIGHT))
        side.setMaterial_(7)          # sidebar
        side.setBlendingMode_(0)      # behind the window
        side.setTranslatesAutoresizingMaskIntoConstraints_(False)
        root.addSubview_(side)
        side.topAnchor().constraintEqualToAnchor_(root.topAnchor()).setActive_(True)
        side.bottomAnchor().constraintEqualToAnchor_(root.bottomAnchor()).setActive_(True)
        side.leadingAnchor().constraintEqualToAnchor_(root.leadingAnchor()).setActive_(True)
        _width(side, SIDEBAR_WIDTH)

        self.name = _label("Sayso", 15, WEIGHT_BOLD)
        self.status = _label("", 12, secondary=True, wrap=True)
        head = _stack([self.name], spacing=2)
        _fill(head, self.status)
        self.tabs: dict[str, NSButton] = {}
        tab_views = []
        for number, tab in enumerate(t.TABS, start=1):
            button = NSButton.buttonWithTitle_target_action_(
                t.TAB_TITLES[tab], self._target(lambda _s, tab=tab: self.show_tab(tab), page=False),
                "fire:")
            button.setButtonType_(1)              # push on, push off: shows which page is open
            button.setBezelStyle_(13)             # recessed: a quiet pill, as a sidebar row
            button.setAlignment_(0)
            button.setShowsBorderOnlyWhileMouseInside_(True)
            button.setKeyEquivalent_(str(number))
            button.setKeyEquivalentModifierMask_(COMMAND)
            button.setToolTip_(f"{t.TAB_TITLES[tab]} (Command-{number})")
            _width(button, SIDEBAR_WIDTH - 28)
            button.heightAnchor().constraintEqualToConstant_(32).setActive_(True)
            self.tabs[tab] = button
            tab_views.append(button)
        self.privacy = _label("", 12, secondary=True, wrap=True)
        privacy_card = _card(self.privacy, fill=NSColor.controlBackgroundColor(),
                             border=NSColor.separatorColor(), radius=10, pad=(12, 12))
        spacer = NSView.alloc().initWithFrame_(NSMakeRect(0, 0, 10, 10))
        spacer.setContentHuggingPriority_forOrientation_(1, 1)
        column = _stack(spacing=18)
        _fill(column, head)
        column.addArrangedSubview_(_stack(tab_views, spacing=4))
        column.addArrangedSubview_(spacer)
        _fill(column, privacy_card)
        side.addSubview_(column)
        _pin(column, side, TOP_INSET, 14, 18, 14)

        # Every page but History scrolls as one page.
        scroll = NSScrollView.alloc().initWithFrame_(NSMakeRect(SIDEBAR_WIDTH, 0, WIDTH - SIDEBAR_WIDTH, HEIGHT))
        scroll.setHasVerticalScroller_(True)
        scroll.setDrawsBackground_(True)
        scroll.setBackgroundColor_(NSColor.textBackgroundColor())
        self._beside(root, side, scroll)
        doc = _HomeFlipped.alloc().initWithFrame_(NSMakeRect(0, 0, WIDTH - SIDEBAR_WIDTH, HEIGHT))
        doc.setTranslatesAutoresizingMaskIntoConstraints_(False)
        scroll.setDocumentView_(doc)
        clip = scroll.contentView()
        doc.topAnchor().constraintEqualToAnchor_(clip.topAnchor()).setActive_(True)
        doc.leadingAnchor().constraintEqualToAnchor_(clip.leadingAnchor()).setActive_(True)
        doc.trailingAnchor().constraintEqualToAnchor_(clip.trailingAnchor()).setActive_(True)
        self.scroll, self.doc = scroll, doc
        self.page = _stack(spacing=18)
        doc.addSubview_(self.page)
        _pin(self.page, doc, TOP_INSET, PAGE_INSET, 28, PAGE_INSET)
        self.notice = _label("", 13, secondary=True, wrap=True)

        self.add_field = NSTextField.alloc().initWithFrame_(NSMakeRect(0, 0, 300, 28))
        self.add_field.setPlaceholderString_(t.ADD_PLACEHOLDER)
        self.add_field.setAccessibilityLabel_(t.ADD_PLACEHOLDER)
        self.add_field.setTarget_(self._target(lambda _s: self._add(), page=False))
        self.add_field.setAction_("fire:")
        self.add_button = NSButton.buttonWithTitle_target_action_(
            t.ADD, self._target(lambda _s: self._add(), page=False), "fire:")
        self.add_button.setBezelColor_(NSColor.controlAccentColor())
        self.add_button.setAccessibilityLabel_(t.ADD)

        self._build_history(root, side)

    @staticmethod
    def _beside(root, side, view) -> None:
        view.setTranslatesAutoresizingMaskIntoConstraints_(False)
        root.addSubview_(view)
        view.topAnchor().constraintEqualToAnchor_(root.topAnchor()).setActive_(True)
        view.bottomAnchor().constraintEqualToAnchor_(root.bottomAnchor()).setActive_(True)
        view.trailingAnchor().constraintEqualToAnchor_(root.trailingAnchor()).setActive_(True)
        view.leadingAnchor().constraintEqualToAnchor_(side.trailingAnchor()).setActive_(True)

    def _build_history(self, root, side) -> None:
        """History: a fixed header (title, search, the three numbers, a notice) over a list whose
        rows are reused (history_list), so a change redraws only the rows that changed."""
        pane = _HomePane.alloc().initWithFrame_(NSMakeRect(0, 0, WIDTH - SIDEBAR_WIDTH, HEIGHT))
        pane.setWantsLayer_(True)
        pane.paint()
        self._beside(root, side, pane)
        self.history_pane = pane

        self.search = NSSearchField.alloc().initWithFrame_(NSMakeRect(0, 0, 260, 28))
        self.search.setPlaceholderString_(t.SEARCH_PLACEHOLDER)
        self.search.setTarget_(self._target(
            lambda s: self._act(m.A_SEARCH, str(s.stringValue())[:200]), page=False))
        self.search.setAction_("fire:")
        _width(self.search, 240)
        title = _label(t.HISTORY_TITLE, 26, WEIGHT_BOLD)
        self.history_subtitle = _label(t.HISTORY_SUBTITLE, 14, secondary=True, wrap=True)
        words = _stack([title], spacing=4)
        _fill(words, self.history_subtitle)
        top = _stack([words, self.search], vertical=False, spacing=16, align=4)  # bottoms line up
        # Fill: the words take every point the search field does not, and the field sits at the
        # right edge of the page at any width.
        top.setDistribution_(0)
        words.setHuggingPriority_forOrientation_(1, 0)
        self.search.setContentHuggingPriority_forOrientation_(750, 0)
        self.stats_row = _stack(vertical=False, spacing=14)
        self.stats_row.setDistribution_(1)   # fill equally
        self.history_notice = _label("", 13, secondary=True, wrap=True)
        self.history_empty = _label("", 14, secondary=True, wrap=True)
        self.history_off_how = _label(t.HISTORY_OFF_HOW, 13, secondary=True, wrap=True)
        header = _stack(spacing=14)
        for view in (top, self.stats_row, self.history_notice, self.history_empty,
                     self.history_off_how):
            _fill(header, view)
        header.setDetachesHiddenViews_(True)
        pane.addSubview_(header)
        header.topAnchor().constraintEqualToAnchor_constant_(pane.topAnchor(), TOP_INSET).setActive_(True)
        header.leadingAnchor().constraintEqualToAnchor_constant_(pane.leadingAnchor(), PAGE_INSET).setActive_(True)
        header.trailingAnchor().constraintEqualToAnchor_constant_(pane.trailingAnchor(), -PAGE_INSET).setActive_(True)
        self.history_list = HistoryList(self._act)
        listing = self.history_list.view
        pane.addSubview_(listing)
        listing.topAnchor().constraintEqualToAnchor_constant_(header.bottomAnchor(), 10).setActive_(True)
        listing.leadingAnchor().constraintEqualToAnchor_constant_(pane.leadingAnchor(), PAGE_INSET - 14).setActive_(True)
        listing.trailingAnchor().constraintEqualToAnchor_constant_(pane.trailingAnchor(), -(PAGE_INSET - 14)).setActive_(True)
        listing.bottomAnchor().constraintEqualToAnchor_(pane.bottomAnchor()).setActive_(True)

    # ---- drawing ----------------------------------------------------------------------------------

    def show_tab(self, tab: str) -> None:
        if tab not in t.TABS:
            return
        if tab != self.tab:
            self.home.clear_notices()   # a notice belongs to the page it was shown on
        self.tab = tab
        self._drawn = None
        self.reload()
        self.doc.scrollPoint_((0, 0))

    def reload(self) -> None:
        """Draw the sidebar and the page. A page whose data did not change is not redrawn."""
        side = self.home.sidebar()
        self.status.setStringValue_(side.status)
        self.privacy.setStringValue_(side.privacy)
        for tab in side.tabs:
            button = self.tabs[tab.id]
            button.setAttributedTitle_(self._tab_title(tab))
            button.setState_(1 if tab.id == self.tab else 0)
            button.setAccessibilityLabel_(tab.title + (f", {tab.count}" if tab.count else ""))
        history = self.tab == t.TAB_HISTORY
        self.history_pane.setHidden_(not history)
        self.scroll.setHidden_(history)
        if history:
            self._history(self.home.history_page())
            return
        if self.home.word_added:
            self.home.word_added = False
            self.add_field.setStringValue_("")   # cleared only once the word went in
        head = (self.tab, self._broken())
        if head != self._head:
            # The header lives as long as the page, so the add field keeps the focus while the
            # list under it is redrawn.
            self._head, self._drawn = head, None
            self._clear(self.page)
            self._draw_head()
            self.body = _stack(spacing=18)
            _fill(self.page, self.body)
        page = self._page_data()
        if page == self._drawn:
            return
        self._drawn = page
        self._page_keep = []
        self._clear(self.body)
        notice = self.home.notices.get(self.tab, "")
        if notice:
            self.notice.setStringValue_(notice)
            _fill(self.body, self.notice)
        if self._broken():
            self._file_problem(self._broken(), t.OPEN_SETTINGS_FOLDER, m.A_FOLDER)
            return
        {t.TAB_DICTIONARY: self._dictionary, t.TAB_STYLES: self._styles,
         t.TAB_SETTINGS: self._settings}[self.tab](page)

    def _broken(self) -> str:
        """Why this page cannot be used, or "" when it can."""
        return self.home.config_broken() if self.tab in (t.TAB_STYLES, t.TAB_SETTINGS) else ""

    @staticmethod
    def _clear(stack) -> None:
        for view in list(stack.arrangedSubviews()):
            stack.removeArrangedSubview_(view)
            view.removeFromSuperview()

    def _draw_head(self) -> None:
        if self.tab == t.TAB_DICTIONARY:
            self._header(t.DICTIONARY_TITLE, t.DICTIONARY_SUBTITLE)
            add = _stack([self.add_field, self.add_button], vertical=False, spacing=10)
            self.add_field.setContentHuggingPriority_forOrientation_(1, 0)
            _fill(self.page, add)
        elif self.tab == t.TAB_STYLES:
            self._header(t.STYLES_TITLE, t.STYLES_SUBTITLE)
        else:
            self._header(t.SETTINGS_TITLE)

    def _tab_title(self, tab: m.Tab):
        style = NSMutableParagraphStyle.alloc().init()
        style.setTabStops_([NSTextTab.alloc().initWithTextAlignment_location_options_(
            1, SIDEBAR_WIDTH - 60, {})])   # right-aligned count
        selected = tab.id == self.tab
        return NSAttributedString.alloc().initWithString_attributes_(
            f"{tab.title}\t{tab.count}" if tab.count else tab.title,
            {NSParagraphStyleAttributeName: style,
             NSForegroundColorAttributeName: NSColor.labelColor(),
             NSFontAttributeName: _font(14, WEIGHT_SEMIBOLD if selected else WEIGHT_MEDIUM)})

    def _page_data(self):
        notice = self.home.notices.get(self.tab, "")
        if self._broken():
            return (self.tab, notice, "broken")
        if self.tab == t.TAB_DICTIONARY:
            words = self.home.words()
            return (self.tab, notice, tuple(words) if words is not None else None,
                    self.home.words_problem(), self.home.words_note())
        if self.tab == t.TAB_STYLES:
            return (self.tab, notice, self.home.styles_page())
        return (self.tab, notice, self.home.settings_rows())

    def _header(self, title: str, subtitle: str = "") -> None:
        words = _stack([_label(title, 26, WEIGHT_BOLD)], spacing=4)
        if subtitle:
            _fill(words, _label(subtitle, 14, secondary=True, wrap=True))
        _fill(self.page, words)

    def _file_problem(self, text: str, button: str, action: str) -> None:
        """What is wrong with a file, in place of what the page shows, and the way to its folder."""
        _fill(self.body, _label(text, 14, wrap=True))
        self.body.addArrangedSubview_(self._button(button, lambda: self._act(action)))

    # ---- History ----------------------------------------------------------------------------------

    def _history(self, page) -> None:
        self.history_subtitle.setHidden_(not page.enabled)
        self.search.setHidden_(not page.enabled)
        labels = tuple(label for label, _value in page.stats)
        if labels != self._stats_labels:
            self._clear(self.stats_row)
            self._stats_values = []
            for label in labels:
                value = _label("", 26, WEIGHT_BOLD)
                card = _card(_stack([_label(label, 12, WEIGHT_MEDIUM, secondary=True), value],
                                    spacing=4))
                card.setAccessibilityElement_(True)
                self.stats_row.addArrangedSubview_(card)
                self._stats_values.append((card, label, value))
            self._stats_labels = labels
        for (card, label, value), (_label_text, number) in zip(self._stats_values, page.stats):
            if value.stringValue() != number:
                value.setStringValue_(number)
                card.setAccessibilityLabel_(f"{label}: {number}")
        self.stats_row.setHidden_(not page.stats)
        notice = self.home.notices.get(t.TAB_HISTORY, "")
        self.history_notice.setStringValue_(notice)
        self.history_notice.setHidden_(not notice)
        self.history_empty.setStringValue_(page.empty)
        self.history_empty.setHidden_(not page.empty)
        self.history_off_how.setHidden_(page.enabled)
        self.history_list.show(items_of(page))

    # ---- Dictionary -------------------------------------------------------------------------------

    def _add(self) -> None:
        # The field is cleared once the word is in (Home.word_added); on a refusal it keeps what
        # was typed, so it can be fixed.
        self._act(m.A_ADD, str(self.add_field.stringValue())[:200])

    def _dictionary(self, data) -> None:
        words, problem, note = data[2:]
        for control in (self.add_field, self.add_button):
            control.setEnabled_(not (problem or note))
        if problem:
            self._file_problem(problem, t.OPEN_FOLDER, m.A_DICTIONARY_FOLDER)
            return
        if words is None:
            _fill(self.body, _label(t.HISTORY_LOADING, 13, secondary=True))
            return
        if note or not words:
            _fill(self.body, _label(note or t.DICTIONARY_EMPTY, 14, secondary=not note, wrap=True))
        if words:
            column = _stack(spacing=0)
            for index, word in enumerate(words):
                if index:
                    rule = NSBox.alloc().initWithFrame_(NSMakeRect(0, 0, 10, 1))
                    rule.setBoxType_(2)   # separator
                    _fill(column, rule)
                _fill(column, self._word_row(word, fixed=bool(note)))
            _fill(self.body, _card(column, fill=NSColor.textBackgroundColor(),
                                   border=NSColor.separatorColor(), pad=(0, 0)))
        remove_all = self._button(t.REMOVE_ALL, lambda: self._act(m.A_REMOVE_ALL), red=True)
        remove_all.setEnabled_(bool(words) and not note)
        self.body.addArrangedSubview_(remove_all)

    def _word_row(self, word, *, fixed: bool) -> NSView:
        """The word (cut with "…" when long, whole in its tooltip) with how it was heard under it,
        where it came from in a column of its own, and Remove (dimmed for a `fixed` word)."""
        name = _label(word.word, 15, WEIGHT_SEMIBOLD, selectable=True, truncate=True)
        left = _stack([name], spacing=2)
        if word.heard:
            _fill(left, _label(word.heard, 13, secondary=True, wrap=True))
        left.widthAnchor().constraintGreaterThanOrEqualToConstant_(WORD_MIN_WIDTH).setActive_(True)
        left.setHuggingPriority_forOrientation_(1, 0)   # the word column takes the spare room
        origin = _label(word.origin, 12, secondary=True, truncate=True)
        _width(origin, ORIGIN_WIDTH)
        remove = self._button(t.REMOVE, lambda: self._act(m.A_REMOVE, word.word),
                              label=f"{t.REMOVE} {word.word}")
        remove.setEnabled_(not fixed)
        remove.setContentCompressionResistancePriority_forOrientation_(750, 0)
        remove.setContentHuggingPriority_forOrientation_(750, 0)   # Remove keeps its own width
        row = _stack([left, origin, remove], vertical=False, spacing=16)
        # Fill, not the stack's default gravity: every row is as wide as the card, so the origin
        # column and Remove line up whether or not a row has a "heard as" line.
        row.setDistribution_(0)
        box = NSView.alloc().initWithFrame_(NSMakeRect(0, 0, 100, 40))
        box.addSubview_(row)
        _pin(row, box, 12, 18, 12, 18)
        return box

    # ---- Styles -----------------------------------------------------------------------------------

    def _styles(self, data) -> None:
        page = data[2]
        if page.script_supported:
            cards = []
            for script, example, note in (("roman", t.SCRIPT_ROMAN_EXAMPLE, t.SCRIPT_ROMAN_NOTE),
                                          ("devanagari", t.SCRIPT_DEVANAGARI_EXAMPLE,
                                           t.SCRIPT_DEVANAGARI_NOTE)):
                chosen = page.script == script
                radio = NSButton.radioButtonWithTitle_target_action_(
                    example, self._target(lambda _s, script=script: self._set(m.A_SCRIPT, script)),
                    "fire:")
                radio.setFont_(_font(17, WEIGHT_MEDIUM))
                radio.setState_(1 if chosen else 0)
                radio.setAccessibilityLabel_(f"{example}, {note}")
                inner = _stack([radio], spacing=4)
                _fill(inner, _label(note, 12, secondary=True, wrap=True))
                border = NSColor.controlAccentColor() if chosen else NSColor.separatorColor()
                card = _card(inner, fill=NSColor.textBackgroundColor(), border=border)
                if chosen:
                    card.setBorderWidth_(2.0)
                cards.append(card)
            row = _stack(cards, vertical=False, spacing=12)
            row.setDistribution_(1)
            section = _stack([_label(t.HINDI_WORDS_IN, 14, WEIGHT_SEMIBOLD)], spacing=10)
            _fill(section, row)
            section.addArrangedSubview_(_label(t.SCRIPT_APPLIES, 12, secondary=True))
            _fill(self.body, section)

        titles = [c.title for c in page.strengths]
        segments = NSSegmentedControl.segmentedControlWithLabels_trackingMode_target_action_(
            titles, 0, self._target(lambda s: self._pick_strength(s, page)), "fire:")
        segments.setSelectedSegment_([c.id for c in page.strengths].index(page.strength))
        segments.setAccessibilityLabel_(t.CLEANUP)
        cleanup = _stack([_label(t.CLEANUP, 14, WEIGHT_SEMIBOLD), segments], spacing=10)
        _fill(cleanup, _label(page.strength_note, 13, secondary=True, wrap=True))
        _fill(self.body, cleanup)

        by_app = _stack([_label(t.BY_APP, 14, WEIGHT_SEMIBOLD)], spacing=10)
        if page.apps:
            column = _stack(spacing=10)
            for style in page.apps:
                name = _label(style.app, 14, WEIGHT_SEMIBOLD, truncate=True)
                name.setToolTip_(style.bundle or style.app)
                name.setContentHuggingPriority_forOrientation_(1, 0)
                tag = _label(style.style, 12, WEIGHT_SEMIBOLD, color=NSColor.controlAccentColor())
                tag.setContentCompressionResistancePriority_forOrientation_(750, 0)
                _fill(column, _stack([name, tag], vertical=False, spacing=14))
            _fill(by_app, _card(column, fill=NSColor.textBackgroundColor(),
                                border=NSColor.separatorColor(), pad=(18, 12)))
        if page.apps_note:
            _fill(by_app, _label(page.apps_note, 13, secondary=True, wrap=True))
        _fill(self.body, by_app)

    def _pick_strength(self, control, page) -> None:
        index = control.selectedSegment()
        if 0 <= index < len(page.strengths):
            self._set(m.A_STRENGTH, page.strengths[index].id)

    # ---- Settings ---------------------------------------------------------------------------------

    def _settings(self, data) -> None:
        rows = data[2]
        for row in rows:
            _fill(self.body, self._setting_row(row))
        delete_all = self._button(t.DELETE_ALL, lambda: self._act(m.A_DELETE_ALL), red=True)
        folder = self._button(t.OPEN_SETTINGS_FOLDER, lambda: self._act(m.A_FOLDER))
        self.body.addArrangedSubview_(_stack([delete_all, folder], vertical=False, spacing=10))

    def _setting_row(self, row: m.SettingRow) -> NSView:
        """The words on the left and the controls on the right, by explicit constraints: the
        controls keep their size and the words wrap in what is left. A row with two pop-ups puts
        them under its words, where each has room for its longest choice."""
        words = _stack([_label(row.title, 14, WEIGHT_SEMIBOLD)], spacing=3)
        _fill(words, _label(row.desc, 13, secondary=True, wrap=True))
        if row.note:
            _fill(words, _label(row.note, 12, WEIGHT_MEDIUM, wrap=True,
                                color=NSColor.systemOrangeColor()))
        controls = [self._popup(popup) for popup in row.popups]
        if row.value:
            controls.append(_label(row.value, 13, WEIGHT_MEDIUM))
        for button in row.buttons:
            controls.append(self._button(button.title, lambda a=button.action: self._act(a),
                                         red=button.destructive))
        if row.switch is not None:
            controls.append(self._switch(row.switch, labelled=bool(row.popups)))
        right = _stack(controls, vertical=False, spacing=10)
        words.setHuggingPriority_forOrientation_(1, 0)       # the words take what is left
        for view in [right, *controls]:
            view.setContentHuggingPriority_forOrientation_(750, 0)
            view.setContentCompressionResistancePriority_forOrientation_(760, 0)
            if isinstance(view, NSStackView):
                # A stack ignores its content hugging and has a hugging of its own. Without it, a
                # switch with a title (a stack too) took the row's spare room and left the edge.
                view.setHuggingPriority_forOrientation_(750, 0)
        box = NSView.alloc().initWithFrame_(NSMakeRect(0, 0, 400, 60))
        box.setTranslatesAutoresizingMaskIntoConstraints_(False)
        box.addSubview_(words)
        box.addSubview_(right)
        a = lambda c: c.setActive_(True)   # noqa: E731
        a(words.topAnchor().constraintEqualToAnchor_(box.topAnchor()))
        a(words.leadingAnchor().constraintEqualToAnchor_(box.leadingAnchor()))
        if len(row.popups) >= 2:
            a(words.trailingAnchor().constraintEqualToAnchor_(box.trailingAnchor()))
            a(right.topAnchor().constraintEqualToAnchor_constant_(words.bottomAnchor(), 12))
            a(right.leadingAnchor().constraintEqualToAnchor_(box.leadingAnchor()))
            a(right.trailingAnchor().constraintLessThanOrEqualToAnchor_(box.trailingAnchor()))
            a(right.bottomAnchor().constraintEqualToAnchor_(box.bottomAnchor()))
        else:
            a(right.trailingAnchor().constraintEqualToAnchor_(box.trailingAnchor()))
            a(right.topAnchor().constraintEqualToAnchor_(box.topAnchor()))
            a(words.trailingAnchor().constraintEqualToAnchor_constant_(right.leadingAnchor(), -20))
            a(words.bottomAnchor().constraintLessThanOrEqualToAnchor_(box.bottomAnchor()))
            a(right.bottomAnchor().constraintLessThanOrEqualToAnchor_(box.bottomAnchor()))
            # The box is as tall as the taller of the two.
            for view in (words, right):
                tight = view.bottomAnchor().constraintEqualToAnchor_(box.bottomAnchor())
                tight.setPriority_(250)
                tight.setActive_(True)
        return _card(box, pad=(20, 16))

    def _popup(self, popup: m.Popup):
        button = NSPopUpButton.alloc().initWithFrame_pullsDown_(NSMakeRect(0, 0, 200, 28), False)
        button.setAutoenablesItems_(False)
        for choice in popup.choices:
            button.addItemWithTitle_(choice.title)
            item = button.lastItem()
            item.setRepresentedObject_(choice.id)
            item.setEnabled_(choice.enabled)
            if choice.id == popup.selected:
                button.selectItem_(item)
        button.setAccessibilityLabel_(popup.label)
        button.setToolTip_(popup.label)
        button.setTarget_(self._target(lambda s, action=popup.action: self._pick(s, action)))
        button.setAction_("fire:")
        return button

    def _pick(self, button, action: str) -> None:
        choice = button.selectedItem().representedObject() if button.selectedItem() else None
        if choice is None:
            return
        choice = str(choice)
        if action == m.A_SPEECH and choice == m.SPEECH_SERVER:
            url = self._ask_server()
            if url is None:
                self._drawn = None
                self.reload()   # back to what is set
                return
            self._set(m.A_SERVER, url)
            return
        self._set(action, choice)

    def _ask_server(self) -> str | None:
        field = NSTextField.alloc().initWithFrame_(NSMakeRect(0, 0, 320, 24))
        field.setPlaceholderString_(t.SERVER_ASK_PLACEHOLDER)
        current = self.home.cfg.stt.remote_url
        if current:
            field.setStringValue_(current)
        box = NSAlert.alloc().init()
        box.setMessageText_(t.SERVER_ASK_TITLE)
        box.setInformativeText_(t.SERVER_ASK_TEXT)
        box.setAccessoryView_(field)
        box.addButtonWithTitle_(t.SERVER_ASK_BUTTON)
        box.addButtonWithTitle_("Cancel")
        box.window().setInitialFirstResponder_(field)
        if box.runModal() != NSAlertFirstButtonReturn:
            return None
        return str(field.stringValue())[:300]

    def _switch(self, switch: m.Switch, *, labelled: bool):
        control = NSSwitch.alloc().initWithFrame_(NSMakeRect(0, 0, 40, 24))
        control.setState_(1 if switch.on else 0)
        control.setEnabled_(switch.enabled)
        control.setAccessibilityLabel_(switch.title)
        control.setTarget_(self._target(lambda s, action=switch.action: self._set(
            action, bool(s.state()))))
        control.setAction_("fire:")
        if not labelled:
            return control
        return _stack([_label(switch.title, 13), control], vertical=False, spacing=8)

    # ---- showing ----------------------------------------------------------------------------------

    def poll(self) -> None:
        """From the app's timer, about once a second while the window is open."""
        if self.window.isVisible():
            self.home.refresh()
            self.reload()

    def show(self) -> None:
        self.home.refresh()
        self._drawn = None
        self.reload()
        NSApplication.sharedApplication().activateIgnoringOtherApps_(True)
        self.window.makeKeyAndOrderFront_(None)

    def closed(self) -> None:
        """The window closed: let go of the dictations it read."""
        self.home.forget()
        self.history_list.clear()
        self._drawn = None
