"""The History list in AppKit: a view-based NSTableView whose rows are reused, so a page of
hundreds of dictations redraws only the rows on screen. Copy, Show Original, Delete, a search and
a new dictation each update in a few milliseconds. The line that says what clean-up did to the
words is right under the text. An open original has its own Use Original button, under its text.
A dictation that failed has a line in place of its text, and only Transcribe Again and Delete.

Each row is laid out by hand from one measurement (`geometry`), and the same measurement gives
the table its row height, so the text can never be cut short: the label is exactly as tall as
the text needs at the width it gets. Narrow rows put the buttons under the text instead of beside
it. Main thread only."""
from __future__ import annotations

import math
from typing import Callable

import objc
from AppKit import (NSAnimationContext, NSBox, NSButton, NSColor, NSFont, NSIndexSet, NSMakeRect,
                    NSScrollView, NSTableColumn, NSTableView, NSTextField, NSView)
from Foundation import NSObject

from . import text as t

PAD_X, PAD_Y, GAP = 14.0, 12.0, 6.0
META_H = 16.0
NOTE_GAP = 4.0               # between the text and the line about clean-up
BUTTON_GAP = 6.0
SIDE_GAP = 16.0
MIN_TEXT_BESIDE = 300.0      # narrower than this, the buttons go under the text
BOX_PAD_X, BOX_PAD_Y, BOX_TITLE_H = 12.0, 10.0, 14.0
BOX_GAP = 8.0                # between the original and its Use Original button
DAY_H, MORE_H = 34.0, 32.0
WEIGHT_SEMIBOLD = 0.3
BODY_SIZE, ORIGINAL_SIZE, NOTE_SIZE = 14.0, 13.0, 12.0
_CACHE_MAX = 4000

DAY, ROW, MORE = "day", "row", "more"


def _font(size: float, weight: float = 0.0):
    return NSFont.systemFontOfSize_weight_(size, weight)


class _Measure:
    """Labels set up exactly as the rows' labels are, used only to ask how tall a text is."""

    def __init__(self) -> None:
        self.body = self._field(BODY_SIZE)
        self.original = self._field(ORIGINAL_SIZE)
        self.note = self._field(NOTE_SIZE)
        probe = NSButton.buttonWithTitle_target_action_("x", None, None)
        self.button_h = math.ceil(probe.fittingSize().height)
        self._widths: dict[str, float] = {}

    @staticmethod
    def _field(size: float):
        field = NSTextField.wrappingLabelWithString_("")
        field.setFont_(_font(size))
        field.setSelectable_(True)
        return field

    def height(self, field, text: str, width: float) -> float:
        field.setStringValue_(text)
        size = field.cell().cellSizeForBounds_(NSMakeRect(0, 0, max(width, 1.0), 1.0e7))
        return math.ceil(size.height)

    def button_w(self, title: str) -> float:
        if title not in self._widths:
            button = NSButton.buttonWithTitle_target_action_(title, None, None)
            self._widths[title] = math.ceil(button.fittingSize().width)
        return self._widths[title]


def _buttons_width(titles, measure: _Measure) -> float:
    widths = [measure.button_w(x) for x in titles]
    return sum(widths) + BUTTON_GAP * (len(widths) - 1)


class Geometry:
    """Where everything in one row goes, top-down (the row view is flipped). Whether the buttons
    sit beside the text or under it depends on the width only (measured with Copy, Paste, Hide
    Original and Delete), so every row at one width is laid out the same way. Transcribe Again is a
    second line of buttons beside the text, and the last button under it."""

    def __init__(self, row, width: float, measure: _Measure) -> None:
        most = _buttons_width((t.COPY, t.PASTE, t.HIDE_ORIGINAL, t.DELETE), measure)
        inner = max(width - 2 * PAD_X, 80.0)
        beside = inner - SIDE_GAP - most >= MIN_TEXT_BESIDE
        text_w = inner - SIDE_GAP - most if beside else inner
        y = PAD_Y
        self.meta = (PAD_X, y, text_w, META_H)
        y += META_H + GAP
        body_h = measure.height(measure.body, row.text, text_w)
        self.body = (PAD_X, y, text_w, body_h)
        y += body_h
        self.note = None
        if row.note:
            y += NOTE_GAP
            note_h = measure.height(measure.note, row.note, text_w)
            self.note = (PAD_X, y, text_w, note_h)
            y += note_h
        bh = measure.button_h
        self.box = self.box_title = self.original = self.use_original = None
        if row.original_open:
            y += 8
            orig_h = measure.height(measure.original, row.original, text_w - 2 * BOX_PAD_X)
            box_h = BOX_PAD_Y + BOX_TITLE_H + 4 + orig_h + BOX_GAP + bh + BOX_PAD_Y
            self.box = (PAD_X, y, text_w, box_h)
            self.box_title = (PAD_X + BOX_PAD_X, y + BOX_PAD_Y, text_w - 2 * BOX_PAD_X, BOX_TITLE_H)
            orig_y = y + BOX_PAD_Y + BOX_TITLE_H + 4
            self.original = (PAD_X + BOX_PAD_X, orig_y, text_w - 2 * BOX_PAD_X, orig_h)
            self.use_original = (PAD_X + BOX_PAD_X, orig_y + orig_h + BOX_GAP,
                                 min(measure.button_w(t.USE_ORIGINAL), text_w - 2 * BOX_PAD_X), bh)
            y += box_h
        lines = self._button_lines(row, beside)
        buttons_h = len(lines) * (bh + BUTTON_GAP) - BUTTON_GAP
        if beside:
            left, by = PAD_X + text_w + SIDE_GAP, PAD_Y - 2
        else:
            y += 10
            left, by = PAD_X, y
            y += buttons_h
        self.buttons = []
        for titles in lines:
            x = left
            for title in titles:
                # As wide at work as before, so nothing moves.
                w = (max(measure.button_w(t.AGAIN), measure.button_w(t.AGAIN_WORKING))
                     if title == row.again else measure.button_w(title))
                self.buttons.append((title, (x, by, w, bh)))
                x += w + BUTTON_GAP
            by += bh + BUTTON_GAP
        self.height = max(y + PAD_Y, 2 * PAD_Y + buttons_h)

    @classmethod
    def _button_lines(cls, row, beside: bool) -> list[list[str]]:
        if row.failed:
            return [[row.again, t.DELETE]]
        first = [t.COPY, t.PASTE] + ([cls._original_title(row)] if row.original else []) + [t.DELETE]
        if not row.again:
            return [first]
        return [first, [row.again]] if beside else [first + [row.again]]

    @staticmethod
    def _original_title(row) -> str:
        return t.HIDE_ORIGINAL if row.original_open else t.SHOW_ORIGINAL


def items_of(page) -> list[tuple]:
    """The table's rows: a day title, then that day's dictations, and a last line when more
    dictations matched than are drawn."""
    items: list[tuple] = []
    for group in page.groups:
        items.append((DAY, group.title))
        items.extend((ROW, row) for row in group.rows)
    if page.more:
        items.append((MORE, page.more))
    return items


class _HomeHistoryCell(NSView):
    """One dictation. Its subviews are placed by hand from a Geometry."""

    def isFlipped(self):
        return True

    def resizeSubviewsWithOldSize_(self, old):
        owner = getattr(self, "owner", None)
        if owner is None:
            objc.super(_HomeHistoryCell, self).resizeSubviewsWithOldSize_(old)
        else:
            owner.place(self)


class _HomeCellAction(NSObject):
    def initWithFn_(self, fn):
        self = objc.super(_HomeCellAction, self).init()
        if self is not None:
            self.fn = fn
        return self

    @objc.IBAction
    def fire_(self, sender):
        self.fn(sender)


def _label(size: float, weight: float = 0.0, *, wrap: bool = False, secondary: bool = False):
    label = NSTextField.wrappingLabelWithString_("") if wrap else NSTextField.labelWithString_("")
    label.setFont_(_font(size, weight))
    if secondary:
        label.setTextColor_(NSColor.secondaryLabelColor())
    if wrap:
        label.setSelectable_(True)
    else:
        label.setLineBreakMode_(4)   # truncate the tail
    return label


def _box(fill, border=None, radius: float = 8.0):
    box = NSBox.alloc().initWithFrame_(NSMakeRect(0, 0, 10, 10))
    box.setBoxType_(4)
    box.setTitlePosition_(0)
    box.setCornerRadius_(radius)
    box.setFillColor_(fill)
    box.setBorderWidth_(1.0 if border is not None else 0.0)
    if border is not None:
        box.setBorderColor_(border)
    return box


class _HomeHistorySource(NSObject):
    """The table's data source and delegate. Holds a weak-in-spirit link to its HistoryList."""

    def numberOfRowsInTableView_(self, table):
        return len(self.owner.items)

    def tableView_viewForTableColumn_row_(self, table, column, index):
        return self.owner.view_for(index)

    def tableView_heightOfRow_(self, table, index):
        return self.owner.height_of(index)

    def tableView_shouldSelectRow_(self, table, index):
        return False

    def tableViewColumnDidResize_(self, note):
        # Not when the table's frame changes: the column follows only after that.
        self.owner.widths_changed()


class HistoryList:
    """The scrolling list. `show(items)` updates it; `act(action, row_id)` is how its buttons
    talk back (Home.act, through the window)."""

    def __init__(self, act: Callable[[str, str], None]) -> None:
        self.act = act
        self.items: list[tuple] = []
        self.measure = _Measure()
        self._geometry: dict[tuple, Geometry] = {}
        table = NSTableView.alloc().initWithFrame_(NSMakeRect(0, 0, 600, 400))
        column = NSTableColumn.alloc().initWithIdentifier_("dictations")
        column.setResizingMask_(1)        # follows the table's width
        column.setWidth_(600)
        table.addTableColumn_(column)
        self.table, self.column = table, column
        self._measured_width = 0
        self._noting = False
        table.setHeaderView_(None)
        if table.respondsToSelector_("setStyle:"):
            table.setStyle_(4)            # plain: rows run edge to edge
        table.setSelectionHighlightStyle_(-1)   # nothing to select; buttons do the work
        table.setIntercellSpacing_((0, 0))
        table.setBackgroundColor_(NSColor.clearColor())
        table.setColumnAutoresizingStyle_(4)   # the one column is as wide as the table
        table.setGridStyleMask_(0)
        table.setAccessibilityLabel_(t.HISTORY_TITLE)
        self.source = _HomeHistorySource.alloc().init()
        self.source.owner = self
        table.setDataSource_(self.source)
        table.setDelegate_(self.source)
        scroll = NSScrollView.alloc().initWithFrame_(NSMakeRect(0, 0, 600, 400))
        scroll.setDocumentView_(table)
        scroll.setHasVerticalScroller_(True)
        scroll.setDrawsBackground_(False)
        scroll.setTranslatesAutoresizingMaskIntoConstraints_(False)
        self.table, self.column, self.view = table, column, scroll

    # ---- the data ---------------------------------------------------------------------------------

    def show(self, items: list[tuple]) -> None:
        """Update the list to `items`. Rows whose data did not change are left alone."""
        old, self.items = self.items, items
        if old == items:
            return
        if len(old) == len(items) and all(a[0] == b[0] for a, b in zip(old, items)):
            changed = [i for i, (a, b) in enumerate(zip(old, items)) if a != b]
            rows = NSIndexSet.indexSet().mutableCopy()
            for i in changed:
                rows.addIndex_(i)
            self.table.reloadDataForRowIndexes_columnIndexes_(rows, NSIndexSet.indexSetWithIndex_(0))
            self._note_heights(rows)
            return
        self.table.reloadData()

    def clear(self) -> None:
        """Drop every row and the measurements (the window closed)."""
        self.items = []
        self._geometry.clear()
        self.table.reloadData()

    def width(self) -> float:
        return max(float(self.column.width()), 200.0)

    def geometry(self, row) -> Geometry:
        key = (row, round(self.width()))
        found = self._geometry.get(key)
        if found is None:
            if len(self._geometry) > _CACHE_MAX:
                self._geometry.clear()
            found = self._geometry[key] = Geometry(row, self.width(), self.measure)
        return found

    def height_of(self, index: int) -> float:
        if not 0 <= index < len(self.items):
            return 1.0
        kind, value = self.items[index]
        if kind == DAY:
            return DAY_H
        if kind == MORE:
            return MORE_H
        return self.geometry(value).height

    def widths_changed(self) -> None:
        """A new width can change every row's height (the text wraps differently)."""
        if not self._noting and self._new_width() and self.items:
            self._note_heights(self._every_row())

    def _new_width(self) -> bool:
        """Whether the width is not the one it was at the last call."""
        old, self._measured_width = self._measured_width, round(self.width())
        return old != self._measured_width

    def _every_row(self):
        return NSIndexSet.indexSetWithIndexesInRange_((0, len(self.items)))

    def _note_heights(self, rows) -> None:
        """New row heights, at once: the table animates them otherwise, and a row would stay at
        its old height (cutting its text) until the animation ran.

        The table can get a new width while it does this (`widths_changed`). Asked for heights again
        before it is done, it prints a warning, and a later macOS will end the app. So the new width
        waits until then, and gets one more round, not one for each change."""
        self._noting = True
        NSAnimationContext.beginGrouping()
        NSAnimationContext.currentContext().setDuration_(0)
        try:
            self.table.noteHeightOfRowsWithIndexesChanged_(rows)
            if self._new_width():
                self.table.noteHeightOfRowsWithIndexesChanged_(self._every_row())
        finally:
            NSAnimationContext.endGrouping()
            self._noting = False

    # ---- the rows ---------------------------------------------------------------------------------

    def view_for(self, index: int):
        if not 0 <= index < len(self.items):
            return None
        kind, value = self.items[index]
        if kind in (DAY, MORE):
            view = self.table.makeViewWithIdentifier_owner_(kind, None)
            if view is None:
                view = self._title_view(kind)
            view.label.setStringValue_(value.upper() if kind == DAY else value)
            return view
        cell = self.table.makeViewWithIdentifier_owner_(ROW, None)
        if cell is None:
            cell = self._new_cell()
        cell.row = value
        cell.meta.setStringValue_(" · ".join(x for x in (value.time, value.words, value.mark) if x))
        cell.body.setStringValue_(value.text)
        cell.body.setTextColor_(NSColor.secondaryLabelColor() if value.failed
                                else NSColor.labelColor())
        cell.body.setAccessibilityLabel_(value.text)
        cell.note.setStringValue_(value.note)
        cell.original.setStringValue_(value.original)
        self.place(cell)
        return cell

    def _title_view(self, kind: str):
        view = _HomeHistoryCell.alloc().initWithFrame_(NSMakeRect(0, 0, 600, DAY_H))
        view.setIdentifier_(kind)
        if kind == DAY:
            label = _label(12, WEIGHT_SEMIBOLD, secondary=True)
            label.setFrame_(NSMakeRect(PAD_X, 12, 400, 16))
        else:
            label = _label(12, secondary=True)
            label.setFrame_(NSMakeRect(PAD_X, 8, 600, 16))
        label.setAutoresizingMask_(2)   # follows the width
        view.addSubview_(label)
        view.label = label
        return view

    def _new_cell(self):
        cell = _HomeHistoryCell.alloc().initWithFrame_(NSMakeRect(0, 0, 600, 80))
        cell.setIdentifier_(ROW)
        cell.owner = self
        cell.background = _box(NSColor.windowBackgroundColor(), radius=10.0)
        cell.box = _box(NSColor.textBackgroundColor(), NSColor.separatorColor())
        cell.meta = _label(12, secondary=True)
        cell.body = _label(BODY_SIZE, wrap=True)
        cell.note = _label(NOTE_SIZE, wrap=True, secondary=True)
        cell.box_title = _label(11, WEIGHT_SEMIBOLD, secondary=True)
        cell.box_title.setStringValue_(t.ORIGINAL.upper())
        cell.original = _label(ORIGINAL_SIZE, wrap=True)
        for view in (cell.background, cell.box, cell.meta, cell.body, cell.note, cell.box_title,
                     cell.original):
            cell.addSubview_(view)
        cell.targets = []
        cell.buttons = {}
        for name, action in ((t.COPY, "history.copy"), (t.PASTE, "history.paste"),
                             (t.SHOW_ORIGINAL, "history.original"), (t.DELETE, "history.delete"),
                             (t.AGAIN, "history.again")):
            target = _HomeCellAction.alloc().initWithFn_(
                lambda _s, c=cell, a=action: self.act(a, c.row.id))
            cell.targets.append(target)
            button = NSButton.buttonWithTitle_target_action_(name, target, "fire:")
            cell.addSubview_(button)
            cell.buttons[name] = button
        target = _HomeCellAction.alloc().initWithFn_(
            lambda _s, c=cell: self.act("history.use_original", c.row.id))
        cell.targets.append(target)
        cell.use_original = NSButton.buttonWithTitle_target_action_(t.USE_ORIGINAL, target, "fire:")
        cell.addSubview_(cell.use_original)
        return cell

    def place(self, cell) -> None:
        """Lay out one row from its Geometry, at the width it has now."""
        row = getattr(cell, "row", None)
        if row is None:
            return
        g = self.geometry(row)
        cell.meta.setFrame_(NSMakeRect(*g.meta))
        cell.body.setFrame_(NSMakeRect(*g.body))
        cell.note.setHidden_(g.note is None)
        if g.note is not None:
            cell.note.setFrame_(NSMakeRect(*g.note))
        opened = g.box is not None
        for view in (cell.box, cell.box_title, cell.original, cell.use_original):
            view.setHidden_(not opened)
        cell.background.setHidden_(not opened)
        if opened:
            cell.box.setFrame_(NSMakeRect(*g.box))
            cell.box_title.setFrame_(NSMakeRect(*g.box_title))
            cell.original.setFrame_(NSMakeRect(*g.original))
            cell.use_original.setFrame_(NSMakeRect(*g.use_original))
            cell.use_original.setAccessibilityLabel_(f"{t.USE_ORIGINAL}, {row.time}")
            cell.background.setFrame_(NSMakeRect(2, 2, cell.frame().size.width - 4, g.height - 4))
        places = dict(g.buttons)
        # The two buttons whose title changes.
        titles = {t.SHOW_ORIGINAL: g._original_title(row), t.AGAIN: row.again}
        for name, button in cell.buttons.items():
            title = titles.get(name, name)
            frame = places.get(title)
            button.setHidden_(frame is None)
            if frame is not None:
                if button.title() != title:
                    button.setTitle_(title)
                button.setFrame_(NSMakeRect(*frame))
                button.setEnabled_(title != t.AGAIN_WORKING)
                button.setAccessibilityLabel_(f"{title}, {row.time}")
