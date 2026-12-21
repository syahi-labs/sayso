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
                    NSBackingStoreBuffered, NSBox, NSButton, NSColor, NSFont, NSFontAttributeName,
                    NSForegroundColorAttributeName, NSMakeRect, NSMutableParagraphStyle,
                    NSParagraphStyleAttributeName, NSPopUpButton, NSScrollView, NSSearchField,
                    NSSegmentedControl, NSStackView, NSSwitch, NSTextField, NSTextTab, NSView,
                    NSVisualEffectView, NSWindow, NSWindowStyleMaskClosable,
                    NSWindowStyleMaskMiniaturizable, NSWindowStyleMaskResizable,
                    NSWindowStyleMaskTitled)
from Foundation import NSObject

from . import dictionary, model as m, text as t
from .home import Home

WIDTH, HEIGHT = 1040, 700
MIN_WIDTH, MIN_HEIGHT = 760, 500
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


class _HomeWrapLabel(NSTextField):
    """A wrapping label that wraps to whatever width the layout gives it."""

    def layout(self):
        objc.super(_HomeWrapLabel, self).layout()
        width = self.frame().size.width
        if width > 0 and abs(self.preferredMaxLayoutWidth() - width) > 0.5:
            self.setPreferredMaxLayoutWidth_(width)
            self.invalidateIntrinsicContentSize()


def _font(size: float, weight: float = 0.0):
    return NSFont.systemFontOfSize_weight_(size, weight)


def _label(text: str, size: float = 13.0, weight: float = 0.0, *, secondary: bool = False,
           wrap: bool = False, selectable: bool = False, color=None):
    label = _HomeWrapLabel.wrappingLabelWithString_(text) if wrap else NSTextField.labelWithString_(text)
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
        self._keep: list = []
        self._page_keep: list = []
        self.tab = t.TAB_HISTORY
        self._drawn = None
        self._head = None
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
        head = _stack([self.name, self.status], spacing=2)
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
        column = _stack([head, _stack(tab_views, spacing=4), spacer], spacing=18)
        _fill(column, privacy_card)
        side.addSubview_(column)
        _pin(column, side, 40, 14, 18, 14)

        scroll = NSScrollView.alloc().initWithFrame_(NSMakeRect(SIDEBAR_WIDTH, 0, WIDTH - SIDEBAR_WIDTH, HEIGHT))
        scroll.setHasVerticalScroller_(True)
        scroll.setDrawsBackground_(True)
        scroll.setBackgroundColor_(NSColor.textBackgroundColor())
        scroll.setTranslatesAutoresizingMaskIntoConstraints_(False)
        root.addSubview_(scroll)
        scroll.topAnchor().constraintEqualToAnchor_(root.topAnchor()).setActive_(True)
        scroll.bottomAnchor().constraintEqualToAnchor_(root.bottomAnchor()).setActive_(True)
        scroll.trailingAnchor().constraintEqualToAnchor_(root.trailingAnchor()).setActive_(True)
        scroll.leadingAnchor().constraintEqualToAnchor_(side.trailingAnchor()).setActive_(True)
        doc = _HomeFlipped.alloc().initWithFrame_(NSMakeRect(0, 0, WIDTH - SIDEBAR_WIDTH, HEIGHT))
        doc.setTranslatesAutoresizingMaskIntoConstraints_(False)
        scroll.setDocumentView_(doc)
        clip = scroll.contentView()
        doc.topAnchor().constraintEqualToAnchor_(clip.topAnchor()).setActive_(True)
        doc.leadingAnchor().constraintEqualToAnchor_(clip.leadingAnchor()).setActive_(True)
        doc.trailingAnchor().constraintEqualToAnchor_(clip.trailingAnchor()).setActive_(True)
        self.scroll, self.doc = scroll, doc

        # The page: a header that lives as long as the tab (so the search and add fields keep the
        # focus while the list under them changes), a notice line, and a body that is redrawn.
        self.page = _stack(spacing=18)
        doc.addSubview_(self.page)
        _pin(self.page, doc, 28, PAGE_INSET, 28, PAGE_INSET)
        self.notice = _label("", 13, secondary=True, wrap=True)

        self.search = NSSearchField.alloc().initWithFrame_(NSMakeRect(0, 0, 260, 28))
        self.search.setPlaceholderString_(t.SEARCH_PLACEHOLDER)
        self.search.setTarget_(self._target(
            lambda s: self.home.act(m.A_SEARCH, str(s.stringValue())[:200]), page=False))
        self.search.setAction_("fire:")
        _width(self.search, 260)
        self.add_field = NSTextField.alloc().initWithFrame_(NSMakeRect(0, 0, 300, 28))
        self.add_field.setPlaceholderString_(t.ADD_PLACEHOLDER)
        self.add_field.setAccessibilityLabel_(t.ADD_PLACEHOLDER)
        self.add_field.setTarget_(self._target(lambda _s: self._add(), page=False))
        self.add_field.setAction_("fire:")
        self.add_button = NSButton.buttonWithTitle_target_action_(
            t.ADD, self._target(lambda _s: self._add(), page=False), "fire:")
        self.add_button.setBezelColor_(NSColor.controlAccentColor())
        self.add_button.setAccessibilityLabel_(t.ADD)

    # ---- drawing ----------------------------------------------------------------------------------

    def show_tab(self, tab: str) -> None:
        if tab not in t.TABS:
            return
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
        head = (self.tab, self.home.cfg.history.enabled)
        if head != self._head:
            # The header lives as long as the page, so the search and add fields keep the focus
            # while the list under them is redrawn.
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
        {t.TAB_HISTORY: self._history, t.TAB_DICTIONARY: self._dictionary,
         t.TAB_STYLES: self._styles, t.TAB_SETTINGS: self._settings}[self.tab](page)

    @staticmethod
    def _clear(stack) -> None:
        for view in list(stack.arrangedSubviews()):
            stack.removeArrangedSubview_(view)
            view.removeFromSuperview()

    def _draw_head(self) -> None:
        if self.tab == t.TAB_HISTORY:
            enabled = self.home.cfg.history.enabled
            self._header(t.HISTORY_TITLE, t.HISTORY_SUBTITLE, self.search if enabled else None)
        elif self.tab == t.TAB_DICTIONARY:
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
        text = NSAttributedString.alloc().initWithString_attributes_(
            f"{tab.title}\t{tab.count}" if tab.count else tab.title,
            {NSParagraphStyleAttributeName: style,
             NSFontAttributeName: _font(14, WEIGHT_SEMIBOLD if selected else WEIGHT_MEDIUM)})
        return text

    def _page_data(self):
        notice = self.home.notices.get(self.tab, "")
        if self.tab == t.TAB_HISTORY:
            return (self.tab, notice, self.home.history_page())
        if self.tab == t.TAB_DICTIONARY:
            words = self.home.words()
            return (self.tab, notice, tuple(words) if words is not None else None)
        if self.tab == t.TAB_STYLES:
            return (self.tab, notice, self.home.styles_page())
        return (self.tab, notice, self.home.settings_rows(), self.home.cfg.history.enabled)

    def _header(self, title: str, subtitle: str = "", right=None) -> None:
        words = [_label(title, 26, WEIGHT_BOLD)]
        if subtitle:
            words.append(_label(subtitle, 14, secondary=True, wrap=True))
        left = _stack(words, spacing=4)
        if right is None:
            _fill(self.page, left)
        else:
            row = _stack([left, right], vertical=False, spacing=16, align=4)   # bottoms line up
            left.setContentHuggingPriority_forOrientation_(1, 0)
            _fill(self.page, row)

    # ---- History ----------------------------------------------------------------------------------

    def _history(self, data) -> None:
        page = data[2]
        if page.stats:
            cards = []
            for label, value in page.stats:
                inner = _stack([_label(label, 12, WEIGHT_MEDIUM, secondary=True),
                                _label(value, 26, WEIGHT_BOLD)], spacing=4)
                card = _card(inner)
                card.setAccessibilityElement_(True)
                card.setAccessibilityLabel_(f"{label}: {value}")
                cards.append(card)
            row = _stack(cards, vertical=False, spacing=14)
            row.setDistribution_(1)   # fill equally
            _fill(self.body, row)
        if page.empty:
            _fill(self.body, _label(page.empty, 14, secondary=True, wrap=True))
            if not page.enabled:
                _fill(self.body, _label(t.HISTORY_OFF_HOW, 13, secondary=True, wrap=True))
        for group in page.groups:
            column = _stack([_label(group.title.upper(), 12, WEIGHT_SEMIBOLD, secondary=True)],
                            spacing=2)
            for row in group.rows:
                _fill(column, self._history_row(row))
            _fill(self.body, column)
        if page.more:
            _fill(self.body, _label(page.more, 12, secondary=True, wrap=True))

    def _history_row(self, row) -> NSView:
        meta = _label(f"{row.time} · {row.words}", 12, secondary=True)
        body = _label(row.text, 14, wrap=True, selectable=True)
        content = _stack([meta], spacing=6)
        _fill(content, body)
        if row.original_open:
            original = _stack([_label(t.ORIGINAL.upper(), 11, WEIGHT_SEMIBOLD, secondary=True)],
                              spacing=4)
            _fill(original, _label(row.original, 13, wrap=True, selectable=True))
            _fill(content, _card(original, fill=NSColor.textBackgroundColor(),
                                 border=NSColor.separatorColor(), radius=8, pad=(12, 10)))
        when = f"{row.time}"
        buttons = [self._button(t.COPY, lambda: self.home.act(m.A_COPY, row.id),
                                label=f"{t.COPY}, {when}"),
                   self._button(t.PASTE, lambda: self.home.act(m.A_PASTE, row.id),
                                label=f"{t.PASTE}, {when}")]
        if row.original:
            title = t.HIDE_ORIGINAL if row.original_open else t.SHOW_ORIGINAL
            buttons.append(self._button(title, lambda: self.home.act(m.A_ORIGINAL, row.id),
                                        label=f"{title}, {when}"))
        buttons.append(self._button(t.DELETE, lambda: self.home.act(m.A_DELETE, row.id),
                                    label=f"{t.DELETE}, {when}"))
        actions = _stack(buttons, vertical=False, spacing=6, align=3)   # tops line up
        line = _stack([content, _spacer(), actions], vertical=False, spacing=16, align=3)
        content.setContentHuggingPriority_forOrientation_(1, 0)
        actions.setContentHuggingPriority_forOrientation_(750, 0)
        actions.setContentCompressionResistancePriority_forOrientation_(750, 0)
        fill = NSColor.windowBackgroundColor() if row.original_open else NSColor.clearColor()
        return _card(line, fill=fill, radius=10, pad=(14, 12))

    # ---- Dictionary -------------------------------------------------------------------------------

    def _add(self) -> None:
        raw = str(self.add_field.stringValue())[:200]
        try:
            dictionary.clean_word(raw)
        except dictionary.DictionaryError:
            self.home.act(m.A_ADD, raw)   # shows why, and keeps what was typed
            return
        self.add_field.setStringValue_("")
        self.home.act(m.A_ADD, raw)

    def _dictionary(self, data) -> None:
        words = data[2]
        if words is None:
            _fill(self.body, _label(t.HISTORY_LOADING, 13, secondary=True))
            return
        if not words:
            _fill(self.body, _label(t.DICTIONARY_EMPTY, 14, secondary=True, wrap=True))
        else:
            column = _stack(spacing=0)
            for index, word in enumerate(words):
                if index:
                    rule = NSBox.alloc().initWithFrame_(NSMakeRect(0, 0, 10, 1))
                    rule.setBoxType_(2)   # separator
                    _fill(column, rule)
                _fill(column, self._word_row(word))
            _fill(self.body, _card(column, fill=NSColor.textBackgroundColor(),
                                   border=NSColor.separatorColor(), pad=(0, 0)))
        remove_all = self._button(t.REMOVE_ALL, lambda: self.home.act(m.A_REMOVE_ALL), red=True)
        remove_all.setEnabled_(bool(words))
        self.body.addArrangedSubview_(remove_all)

    def _word_row(self, word) -> NSView:
        name = _label(word.word, 15, WEIGHT_SEMIBOLD, selectable=True)
        _width(name, 200)
        heard = _label(word.heard, 13, secondary=True, wrap=True)
        origin = _label(word.origin, 12, secondary=True)
        _width(origin, 170)
        remove = self._button(t.REMOVE, lambda: self.home.act(m.A_REMOVE, word.word),
                              label=f"{t.REMOVE} {word.word}")
        row = _stack([name, heard, origin, remove], vertical=False, spacing=16)
        heard.setContentHuggingPriority_forOrientation_(1, 0)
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
                    example, self._target(lambda _s, script=script: self.home.act(m.A_SCRIPT, script)),
                    "fire:")
                radio.setFont_(_font(17, WEIGHT_MEDIUM))
                radio.setState_(1 if chosen else 0)
                radio.setAccessibilityLabel_(f"{example}, {note}")
                inner = _stack([radio, _label(note, 12, secondary=True)], spacing=4)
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
                row = _stack([_label(style.app, 14, WEIGHT_SEMIBOLD, selectable=True),
                              _label(style.style, 12, WEIGHT_SEMIBOLD,
                                     color=NSColor.controlAccentColor())],
                             vertical=False, spacing=14)
                _fill(column, row)
            _fill(by_app, _card(column, fill=NSColor.textBackgroundColor(),
                                border=NSColor.separatorColor(), pad=(18, 12)))
        if page.apps_note:
            _fill(by_app, _label(page.apps_note, 13, secondary=True, wrap=True))
        _fill(self.body, by_app)

    def _pick_strength(self, control, page) -> None:
        index = control.selectedSegment()
        if 0 <= index < len(page.strengths):
            self.home.act(m.A_STRENGTH, page.strengths[index].id)

    # ---- Settings ---------------------------------------------------------------------------------

    def _settings(self, data) -> None:
        rows = data[2]
        for row in rows:
            _fill(self.body, self._setting_row(row))
        delete_all = self._button(t.DELETE_ALL, lambda: self.home.act(m.A_DELETE_ALL), red=True)
        folder = self._button(t.OPEN_SETTINGS_FOLDER, lambda: self.home.act(m.A_FOLDER))
        self.body.addArrangedSubview_(_stack([delete_all, folder], vertical=False, spacing=10))

    def _setting_row(self, row: m.SettingRow) -> NSView:
        words = _stack([_label(row.title, 14, WEIGHT_SEMIBOLD)], spacing=3)
        _fill(words, _label(row.desc, 13, secondary=True, wrap=True))
        if row.note:
            _fill(words, _label(row.note, 12, WEIGHT_MEDIUM, wrap=True,
                                color=NSColor.systemOrangeColor()))
        controls = []
        for popup in row.popups:
            controls.append(self._popup(popup))
        if row.value:
            controls.append(_label(row.value, 13, WEIGHT_MEDIUM))
        for button in row.buttons:
            controls.append(self._button(button.title, lambda a=button.action: self.home.act(a),
                                         red=button.destructive))
        if row.switch is not None:
            controls.append(self._switch(row.switch, labelled=bool(row.popups)))
        right = _stack(controls, vertical=False, spacing=10)
        right.setContentHuggingPriority_forOrientation_(750, 0)
        right.setContentCompressionResistancePriority_forOrientation_(750, 0)
        line = _stack([words, _spacer(), right], vertical=False, spacing=20)
        words.setContentHuggingPriority_forOrientation_(1, 0)
        wide = words.widthAnchor().constraintGreaterThanOrEqualToAnchor_multiplier_(line.widthAnchor(), 0.5)
        wide.setPriority_(490)   # below the window size (500): it never makes the window wider
        wide.setActive_(True)
        return _card(line, pad=(20, 16))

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
            self.home.act(m.A_SERVER, url)
            return
        self.home.act(action, choice)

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
        control.setTarget_(self._target(lambda s, action=switch.action: self.home.act(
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
