"""The Sayso window drawn offscreen, never shown: at any width no text is cut or pushed
out of the window, and a History of hundreds of dictations updates fast. Needs AppKit and a
window server (a logged-in Mac); skipped without them."""
import dataclasses
import json
import time
from datetime import timedelta
from types import SimpleNamespace

import pytest

AppKit = pytest.importorskip("AppKit")
if AppKit.NSScreen.mainScreen() is None:
    pytest.skip("no window server", allow_module_level=True)

from test_home_actions import (NOW, FakeSmart, make, paths,  # noqa: E402,F401  (fixture)
                               write_history)
from test_home_again import FAILED, SAID, save, start  # noqa: E402

from sayso import config  # noqa: E402
from sayso.app import guide  # noqa: E402
from sayso.app.home import history_list, model as m, text as t  # noqa: E402
from sayso.app.home import window as w  # noqa: E402

LIMIT_S = 0.4
WIDEST = 1600
STEP = 4   # a text measured 4 points too wide is cut at 4 widths in a row, and a step finds one
LONG = ("Kavya Labs ka quarterly review Friday ko hai, Meera Iyer slides bhejegi aur hum budget, "
        "hiring plan, Koramangala office ka lease aur naya onboarding flow sab ek saath dekhenge.")


def build(home, app, width=w.MIN_WIDTH, scroll_bars=None):
    """`scroll_bars`: 0 always shown, 1 only while scrolling, or else what this Mac is set to."""
    window = w.HomeWindow(app, home, autosave=False)
    if scroll_bars is not None:
        window.scroll.setScrollerStyle_(scroll_bars)
    window.window.setContentSize_((width, w.MIN_HEIGHT))
    return window


def settle(window):
    view = window.window.contentView()
    for _ in range(4):
        view.layoutSubtreeIfNeeded()


def labels(view):
    out = []
    for sub in view.subviews():
        if sub.isHiddenOrHasHiddenAncestor():
            continue
        if isinstance(sub, AppKit.NSTextField) and not sub.isEditable() and sub.stringValue():
            out.append(sub)
        out.extend(labels(sub))
    return out


def cut_labels(window):
    """Every label whose text needs more height than it got, or that runs out of the window."""
    root = window.window.contentView()
    width = root.bounds().size.width
    bad = []
    for label in labels(root):
        frame = label.frame()
        in_window = label.convertRect_toView_(label.bounds(), root)
        if in_window.origin.x + in_window.size.width > width + 0.5:
            bad.append(("out of the window", str(label.stringValue())[:40]))
        if label.cell().wraps():
            need = label.cell().cellSizeForBounds_(
                AppKit.NSMakeRect(0, 0, frame.size.width, 1.0e7)).height
            if frame.size.height + 1 < need:
                bad.append(("cut", str(label.stringValue())[:40], frame.size.height, need))
        elif label.lineBreakMode() != 4:   # a one-line label must end in "…" when it is cut
            if label.intrinsicContentSize().width > frame.size.width + 1:
                bad.append(("cut without …", str(label.stringValue())[:40]))
    return bad


def long_everything(paths):
    from sayso import config
    from sayso.config import Config

    write_history(paths["history"], LONG, "Chhota sa note.", raw=LONG.lower() + " umm")
    with open(paths["history"], "a", encoding="utf-8") as f:   # five long words, and 35 more
        gone = " ".join(f"{'matlab' * 6}{chr(97 + i % 26)}{i // 26 * 'a'}" for i in range(40))
        f.write(json.dumps({"ts": (NOW - timedelta(hours=1)).isoformat(), "status": "ok",
                            "refined": "Theek hai.", "raw": f"{gone} theek hai"}) + "\n")
    paths["vocab"].write_text(
        "# sayso: added by you 2026-12-20\n"
        "@Kavya Labs Koramangala Indiranagar Whitefield Research Studio = kavya labs, kavya lab, "
        "kavia labs, kaavya labs, kavya laps, kabya labs, kavya labz, kavyaa lab, cavya labs\n"
        "Meera Iyer\n", encoding="utf-8")
    cfg = Config()
    return dataclasses.replace(cfg, refine=dataclasses.replace(
        cfg.refine, apps=(("com.kavyalabs.a-very-long-bundle-identifier-for-a-notes-app", "formal"),)),
        stt=dataclasses.replace(cfg.stt, backend="remote",
                                remote_url="https://speech.kavyalabs.example")), config


@pytest.mark.parametrize("state, tab", [
    *((state, tab) for state in ("long", "bare") for tab in t.TABS),
    ("history off", t.TAB_HISTORY), ("broken", t.TAB_STYLES), ("broken", t.TAB_SETTINGS),
    ("ollama", t.TAB_STYLES), ("ollama", t.TAB_SETTINGS),
    ("not text", t.TAB_DICTIONARY), ("cannot open", t.TAB_DICTIONARY),
    ("newer", t.TAB_DICTIONARY)])
def test_nothing_is_cut_at_any_width(paths, state, tab):
    """Every page in one open window, from its smallest size to a wide one: with long words and a
    notice, with nothing saved yet, with history off, with a mistake in the settings file and with
    a Dictionary that Sayso cannot read or that is from a newer Sayso."""
    from sayso.app import errors

    cfg = long_everything(paths)[0] if state in ("long", "newer") else None
    if state == "ollama":
        cfg = dataclasses.replace(config.Config(), ollama_removed=True)
    if state == "newer":
        with open(paths["vocab"], "a", encoding="utf-8") as f:
            f.write("# sayso: format 2\n")
    elif state == "not text":
        paths["vocab"].write_bytes("Kavya Labs\n".encode("utf-16"))
    elif state == "cannot open":
        paths["vocab"].mkdir()
    home, app, _, _ = make(paths, cfg=cfg, enabled=state != "history off")
    home.refresh()
    if state == "broken":
        app.state.fail(errors.ConfigError("hotkey.mode is 'x'"))
    window = build(home, app)
    window.show_tab(tab)
    if state == "long":
        home.open_ids.add(home._dictations[0].id)
        home.notices[tab] = LONG
        app.use_original_status = "taken"   # a note under a setting
        window.reload()
    cut = {}
    for width in range(w.MIN_WIDTH, WIDEST + 1, STEP):
        window.window.setContentSize_((width, w.MIN_HEIGHT))
        settle(window)
        assert window.window.contentView().bounds().size.width == width   # it did not grow
        if bad := cut_labels(window):
            cut[width] = bad
    assert cut == {}


def test_the_sidebar_is_whole_for_a_server_address_of_any_length(paths):
    """The sidebar keeps its width, so there the words decide, whatever the window's width: with
    some addresses the line that says where the audio goes lost its end."""
    home, app, _, _ = make(paths)
    window = build(home, app)
    cut = {}
    lines = [line for length in range(1, 40) for line in (
        t.PRIVACY_SERVER.format(hosts=f"{'k' * length}.kavyalabs.example"),
        t.PRIVACY_CLOUD.format(hosts=f"the cloud that runs {'k' * length}:120b-cloud"))]
    for line in lines:
        window.privacy.setStringValue_(line)
        settle(window)
        if bad := cut_labels(window):
            cut[line] = bad
    assert cut == {}


def test_a_wrapping_label_is_exactly_as_tall_as_its_text():
    """No line lost and no empty line under it, made wider and narrower in half points: two cards
    that share a row are half a point wider for each point of the window."""
    box = AppKit.NSView.alloc().initWithFrame_(AppKit.NSMakeRect(0, 0, 400, 400))
    label = w._label(LONG, wrap=True)
    label.setTranslatesAutoresizingMaskIntoConstraints_(False)
    box.addSubview_(label)
    label.topAnchor().constraintEqualToAnchor_(box.topAnchor()).setActive_(True)
    label.leadingAnchor().constraintEqualToAnchor_(box.leadingAnchor()).setActive_(True)
    width = label.widthAnchor().constraintEqualToConstant_(200)
    width.setActive_(True)
    wrong = {}
    for half_points in [*range(400, 600), *range(600, 399, -1)]:
        width.setConstant_(half_points / 2)
        for _ in range(4):
            box.layoutSubtreeIfNeeded()
        size = label.frame().size
        text = label.cell().cellSizeForBounds_(AppKit.NSMakeRect(0, 0, size.width, 1.0e7)).height
        if abs(size.height - text) > 1:
            wrong[half_points / 2] = (size.height, text)
    assert wrong == {}


def test_a_long_word_ends_in_an_ellipsis_with_the_whole_word_in_its_tooltip(paths):
    cfg, _ = long_everything(paths)
    home, app, _, _ = make(paths, cfg=cfg)
    home.refresh()
    window = build(home, app)
    window.show_tab(t.TAB_DICTIONARY)
    settle(window)
    word = "Kavya Labs Koramangala Indiranagar Whitefield Research Studio"
    (label,) = [x for x in labels(window.window.contentView()) if x.stringValue() == word]
    assert label.lineBreakMode() == 4 and label.toolTip() == word
    assert label.frame().size.width >= w.WORD_MIN_WIDTH - 1


def controls(view, kind):
    out = []
    for sub in view.subviews():
        if sub.isHiddenOrHasHiddenAncestor():
            continue
        if isinstance(sub, kind):
            out.append(sub)
        out.extend(controls(sub, kind))
    return out


def login_switch(window):
    return a_switch(window, t.LOGIN)


def a_switch(window, label):
    (switch,) = [x for x in controls(window.window.contentView(), AppKit.NSSwitch)
                 if x.accessibilityLabel() == label]
    return switch


def speech_popup(window):
    (popup,) = [x for x in controls(window.window.contentView(), AppKit.NSPopUpButton)
                if x.accessibilityLabel() == t.SPEECH]
    return popup


def test_a_switch_that_failed_goes_back_to_what_applies(paths):
    from sayso.app.permissions import LoginResult

    home, app, shell, _ = make(paths)
    app.login.result = LoginResult(False, "Open at Login needs a signed copy of Sayso.")
    window = build(home, app)
    window.show_tab(t.TAB_SETTINGS)
    for _ in range(2):   # twice: the second failure changes nothing on the page at all
        switch = login_switch(window)
        switch.setState_(1)               # what a click does before the action runs
        window._set(m.A_LOGIN, True)
        assert login_switch(window).state() == 0
    assert app.login.calls == [True, True]


def test_the_talking_switch_is_dimmed_with_its_choice_kept_while_a_server_does_the_speech(paths):
    cfg, _ = long_everything(paths)
    cfg = dataclasses.replace(cfg, stt=dataclasses.replace(cfg.stt, transcribe_while_talking=True))
    home, app, _, _ = make(paths, cfg=cfg)
    window = build(home, app)
    window.show_tab(t.TAB_SETTINGS)
    settle(window)
    switch = a_switch(window, t.TALKING)
    assert switch.state() == 1 and not switch.isEnabled()
    shown = [str(x.stringValue()) for x in labels(window.window.contentView())]
    assert t.TALKING_RULED_OUT["server"] in shown and t.TALKING_DESC in shown
    home.act(m.A_SPEECH, m.SPEECH_LOCAL)
    switch = a_switch(window, t.TALKING)
    assert switch.state() == 1 and switch.isEnabled()


def test_a_refused_server_address_puts_the_pop_up_back_on_this_mac(paths):
    home, app, _, _ = make(paths)
    window = build(home, app)
    window.show_tab(t.TAB_SETTINGS)
    for _ in range(2):   # the same refusal twice: the notice does not change the second time
        popup = speech_popup(window)
        popup.selectItemAtIndex_(1)       # Your Server…, then an address that is refused
        window._set(m.A_SERVER, "speech.kavyalabs.example")
        assert speech_popup(window).titleOfSelectedItem() == t.SPEECH_LOCAL
    assert home.notices[t.TAB_SETTINGS] == t.SERVER_BAD


@pytest.mark.parametrize("saved, filled", [
    ("https://speech.kavyalabs.example", True), ("http://localhost:8000", True), ("", False),
    ("http://meera:hunter2@example.com", False),
    ("https://meera:hunter2@example.com", False),
    ("meera:hunter2%40speech.kavyalabs.example", False),
    ("https://speech.kavyalabs.example/a@b", False),
    ("http://speech.kavyalabs.example", False),   # the window would not take it
])
def test_asking_for_a_server_fills_in_only_an_address_it_would_take(paths, monkeypatch, saved, filled):
    fields = []

    class Box:
        def __getattr__(self, name):
            return lambda *args: None

        @classmethod
        def alloc(cls):
            return cls()

        def init(self):
            return self

        def setAccessoryView_(self, view):
            fields.append(view)

        def window(self):
            return self

        def runModal(self):
            return 0   # not the first button: Cancel

    cfg = dataclasses.replace(config.Config(), stt=dataclasses.replace(
        config.Config().stt, remote_url=saved))
    home, app, _, _ = make(paths, cfg=cfg)
    window = build(home, app)
    monkeypatch.setattr(w, "NSAlert", Box)
    assert window._ask_server() is None
    assert str(fields[-1].stringValue()) == (saved if filled else "")


def components(cg):
    colour = AppKit.NSColor.colorWithCGColor_(cg).colorUsingColorSpace_(
        AppKit.NSColorSpace.sRGBColorSpace())
    return round(colour.redComponent(), 3), round(colour.alphaComponent(), 3)


def expected(window, appearance):
    out = []
    appearance.performAsCurrentDrawingAppearance_(lambda: out.append(
        AppKit.NSColor.textBackgroundColor().CGColor()))
    return components(out[0])


def test_the_history_background_follows_light_and_dark_after_the_window_is_built(paths):
    home, app, _, _ = make(paths)
    light = AppKit.NSAppearance.appearanceNamed_("NSAppearanceNameAqua")
    dark = AppKit.NSAppearance.appearanceNamed_("NSAppearanceNameDarkAqua")
    window = build(home, app)
    window.window.setAppearance_(light)
    window.show_tab(t.TAB_HISTORY)
    settle(window)
    pane = window.history_pane
    assert components(pane.layer().backgroundColor()) == expected(window, light)
    for appearance in (dark, light, dark):   # Auto at sunset, and back
        window.window.setAppearance_(appearance)
        settle(window)
        assert components(pane.layer().backgroundColor()) == expected(window, appearance)
    assert expected(window, light) != expected(window, dark)


def right_edge(view, root):
    """Where the layout puts the end of a view (its alignment rect, without room for a shadow)."""
    frame = view.superview().convertRect_toView_(view.alignmentRectForFrame_(view.frame()), root)
    return round(frame.origin.x + frame.size.width, 1)


@pytest.mark.parametrize("width", [w.MIN_WIDTH, 1400])
def test_right_edges_line_up_at_any_width(paths, width):
    cfg, _ = long_everything(paths)
    paths["vocab"].write_text(
        "@Meera Iyer = meera, mira\nKoramangala\n@Kavya Labs = kavya lab\nIndiranagar\n",
        encoding="utf-8")
    home, app, _, _ = make(paths, cfg=cfg)
    home.refresh()
    window = build(home, app, width=width)
    root = window.window.contentView()
    window.show_tab(t.TAB_DICTIONARY)
    settle(window)
    removes = [x for x in controls(root, AppKit.NSButton) if x.title() == t.REMOVE]
    assert len(removes) == 4
    assert len({right_edge(x, root) for x in removes}) == 1   # with and without "heard as"
    page_right = right_edge(window.add_button, root)
    assert abs(right_edge(removes[0], root) - page_right) <= 40   # at the card's right edge
    window.show_tab(t.TAB_HISTORY)
    settle(window)
    assert right_edge(window.search, root) == right_edge(window.stats_row, root)
    assert window.history_subtitle.frame().size.width >= (
        window.stats_row.frame().size.width - window.search.frame().size.width - 17)


def leaves(stack):
    out = []
    for view in stack.arrangedSubviews():
        out.extend(leaves(view) if isinstance(view, AppKit.NSStackView) else [view])
    return out


def control_ends(window, home):
    """How far each control of each setting ends from the right edge of the page, which is where a
    scroll bar that is always shown begins. Two pop-ups in one setting sit under its words, from the
    left, and are left out."""
    root = window.window.contentView()
    page = right_edge(window.doc, root)
    out = {}
    for row, card in zip(home.settings_rows(), window.body.arrangedSubviews()):
        if len(row.popups) < 2:
            _words, right = card.contentView().subviews()[0].subviews()
            out[row.title] = [round(page - right_edge(x, root), 1) for x in leaves(right)]
    return out


@pytest.mark.parametrize("scroll_bars", [0, 1], ids=["always shown", "shown while scrolling"])
@pytest.mark.parametrize("downloaded", [False, True])   # a button, or words, at the right
def test_every_setting_ends_at_the_right_edge_at_any_width(paths, downloaded, scroll_bars):
    """In a window opened at each width, and in one open window made wider and narrower again."""
    home, app, _, _ = make(paths, smart=FakeSmart(present=downloaded))
    widths = (w.MIN_WIDTH, w.WIDTH, 1300, WIDEST)
    one = build(home, app, scroll_bars=scroll_bars)
    one.show_tab(t.TAB_SETTINGS)
    settle(one)
    first = control_ends(one, home)
    assert {ends[-1] for ends in first.values()} == {w.PAGE_INSET + 20}   # the card's own margin
    for width in (*widths, *reversed(widths)):
        one.window.setContentSize_((width, w.MIN_HEIGHT))
        new = build(home, app, width=width, scroll_bars=scroll_bars)
        new.show_tab(t.TAB_SETTINGS)
        for how, window in (("resized", one), ("opened", new)):
            settle(window)
            assert control_ends(window, home) == first, (how, width)


def row_heights(window):
    """How tall each row of the History table is, and how tall it has to be."""
    rows = window.history_list
    return ([rows.table.rectOfRow_(i).size.height for i in range(len(rows.items))],
            [rows.height_of(i) for i in range(len(rows.items))])


def test_history_rows_are_as_tall_as_their_text_after_a_resize(paths):
    """A row kept the height of an earlier width, and the last lines of a dictation were hidden."""
    write_history(paths["history"], LONG, f"{LONG} {LONG}", "Chhota sa note.")
    home, app, _, _ = make(paths)
    home.refresh()
    window = build(home, app)
    window.show_tab(t.TAB_HISTORY)
    for width in (WIDEST, w.WIDTH, w.MIN_WIDTH, w.WIDTH, WIDEST):   # each in one step
        window.window.setContentSize_((width, w.MIN_HEIGHT))
        settle(window)
        has, needs = row_heights(window)
        assert has == needs, width


class WatchedTable:
    """The History table, which counts how often it is asked for new heights, and how often while it
    is still at it: macOS prints a warning then, and says that a later version will end the app.
    `meanwhile` runs in the middle of each update, as something that changes the width there would."""

    def __init__(self, table):
        self.table, self.meanwhile = table, lambda: None
        self.asked, self.nested, self.at_it = 0, 0, False

    def __getattr__(self, name):
        return getattr(self.table, name)

    def reloadData(self):
        self.table.reloadData()
        self.meanwhile()

    def noteHeightOfRowsWithIndexesChanged_(self, rows):
        self.asked += 1
        self.nested += self.at_it
        outer, self.at_it = self.at_it, True
        self.table.noteHeightOfRowsWithIndexesChanged_(rows)
        self.meanwhile()
        self.at_it = outer


def watched_history(paths):
    ids = write_history(paths["history"], LONG, f"{LONG} {LONG}", "Chhota sa note.",
                        raw=f"umm {LONG.lower()}")
    home, app, _, _ = make(paths)
    home.refresh()
    window = build(home, app)
    window.show_tab(t.TAB_HISTORY)
    settle(window)
    table = window.history_list.table = WatchedTable(window.history_list.table)

    def resize(width):
        window.window.setContentSize_((width, w.MIN_HEIGHT))
        settle(window)

    return home, window, table, resize, ids


@pytest.mark.parametrize("meanwhile", [None, w.MIN_WIDTH, WIDEST],
                         ids=["same width", "narrower meanwhile", "wider meanwhile"])
def test_the_history_table_is_not_asked_for_heights_while_it_is_at_it(paths, meanwhile):
    home, window, table, resize, ids = watched_history(paths)
    steps = {"open an original": lambda: home.act(m.A_ORIGINAL, ids[0]),
             "close it": lambda: home.act(m.A_ORIGINAL, ids[0]),
             "another list": lambda: home.act(m.A_SEARCH, "note"),
             "an empty list": lambda: home.act(m.A_SEARCH, "Koramangala metro"),
             "the whole list": lambda: home.act(m.A_SEARCH, ""),
             "close the window": window.closed}
    for name, step in steps.items():
        for width in (w.WIDTH, 940):   # the list used to miss the second change
            resize(width)
        if meanwhile:
            table.meanwhile = lambda: resize(meanwhile)
        step()
        settle(window)
        table.meanwhile = lambda: None
        has, needs = row_heights(window)
        assert (table.nested, has) == (0, needs), name


def test_a_width_that_changes_with_the_heights_does_not_keep_the_table_busy(paths):
    """A scroll bar can do that: it is needed for the rows as they are without it, and not for the
    rows as they are beside it."""
    home, _window, table, resize, ids = watched_history(paths)
    widths = [w.WIDTH, 1300] * 10
    table.meanwhile = lambda: resize(widths.pop()) if widths else None
    home.act(m.A_ORIGINAL, ids[0])
    assert (table.asked, table.nested) == (2, 0)


def history_lines(path, count):
    with open(path, "w", encoding="utf-8") as f:
        for i in range(count):
            rec = {"ts": (NOW - timedelta(minutes=7 * i)).isoformat(), "status": "ok",
                   "refined": f"Dictation {i}: {LONG}", "raw": f"umm dictation {i} {LONG}",
                   "audio_s": 6.0}
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def timed(window, fn):
    start = time.perf_counter()
    fn()
    settle(window)
    return time.perf_counter() - start


def test_history_updates_fast_with_hundreds_of_rows(paths):
    """Each step takes a few to a few tens of ms here; the old full rebuild took 1.3 to 2.2 s.
    The limit leaves room for a slow or busy machine and still catches that."""
    history_lines(paths["history"], 250)
    home, app, _, _ = make(paths)
    home.refresh()
    window = build(home, app, width=1040)
    window.show_tab(t.TAB_HISTORY)
    settle(window)
    ids = [d.id for d in home._dictations]
    assert len(window.history_list.items) > 200

    def new_dictation():
        with open(paths["history"], "a", encoding="utf-8") as f:
            f.write(json.dumps({"ts": NOW.isoformat(), "status": "ok", "refined": "Naya.",
                                "raw": "naya", "audio_s": 1.0}) + "\n")
        home.refresh()

    steps = {
        "copy": lambda: home.act(m.A_COPY, ids[3]),
        "show original": lambda: home.act(m.A_ORIGINAL, ids[3]),
        "hide original": lambda: home.act(m.A_ORIGINAL, ids[3]),
        "delete": lambda: home.act(m.A_DELETE, ids[5]),
        "search": lambda: home.act(m.A_SEARCH, "Dictation 12"),
        "clear search": lambda: home.act(m.A_SEARCH, ""),
        "new dictation": new_dictation,
        "resize": lambda: window.window.setContentSize_((w.MIN_WIDTH, w.MIN_HEIGHT)),
    }
    slow = {name: round(took * 1000) for name, fn in steps.items()
            if (took := timed(window, fn)) >= LIMIT_S}
    assert slow == {}
    assert len(home._dictations) == 250   # one deleted, one new


def test_closing_the_window_empties_the_list(paths):
    history_lines(paths["history"], 5)
    home, app, _, _ = make(paths)
    home.refresh()
    window = build(home, app)
    window.show_tab(t.TAB_HISTORY)
    assert window.history_list.items
    window.closed()
    assert window.history_list.items == [] and home._dictations is None


def test_a_broken_settings_file_shows_the_notice_and_the_folder_button_only(paths):
    from sayso.app import errors

    home, app, _, _ = make(paths)
    window = build(home, app)
    window.show_tab(t.TAB_SETTINGS)
    for problem, says in ((errors.ConfigError("hotkey.mode is 'x'"), "has a mistake, so these"),
                          (errors.SettingsUnreadable("PermissionError"), "disk is not full")):
        app.state.fail(problem)
        window.reload()
        settle(window)
        shown = [str(x.stringValue()) for x in labels(window.window.contentView())]
        assert home.config_broken() in shown and says in home.config_broken()
        assert "Try Again is in the Sayso menu." in home.config_broken()   # not in this window
        assert t.SHORTCUT not in shown
    window.show_tab(t.TAB_STYLES)
    settle(window)
    assert home.config_broken() in [str(x.stringValue())
                                    for x in labels(window.window.contentView())]
    # The Dictionary is a file of its own, and a failed dictation says nothing about the settings.
    window.show_tab(t.TAB_DICTIONARY)
    settle(window)
    assert home.config_broken() not in [str(x.stringValue())
                                        for x in labels(window.window.contentView())]
    app.state.fail("no microphone")
    window.show_tab(t.TAB_SETTINGS)
    settle(window)
    assert home.config_broken() == ""
    assert t.SHORTCUT in [str(x.stringValue()) for x in labels(window.window.contentView())]


def test_the_styles_page_shows_the_name_of_the_guides_step_and_what_it_is_about(paths):
    home, app, _, _ = make(paths)
    window = build(home, app)
    window.show_tab(t.TAB_STYLES)
    settle(window)
    shown = [str(x.stringValue()) for x in labels(window.window.contentView())]
    assert guide.TITLES[guide.SCRIPT] in shown and t.SCRIPT_APPLIES in shown


@pytest.mark.parametrize("tab", [t.TAB_STYLES, t.TAB_SETTINGS])
def test_both_pages_say_that_ollama_was_removed_until_a_choice(paths, tab):
    home, app, _, _ = make(paths, cfg=dataclasses.replace(config.Config(), ollama_removed=True))
    window = build(home, app)
    window.show_tab(tab)
    settle(window)

    def shown():
        return " ".join(str(x.stringValue()) for x in labels(window.window.contentView()))

    assert shown().count(t.OLLAMA_REMOVED) == 1
    app.handle("tier:basic")
    window.reload()
    settle(window)
    assert "Ollama" not in shown()


def test_a_dictionary_that_sayso_cannot_read_shows_why_and_the_folder_button_only(paths):
    paths["vocab"].write_bytes("Kavya Labs\n".encode("utf-16"))
    home, app, shell, _ = make(paths)
    home.refresh()
    window = build(home, app)
    window.show_tab(t.TAB_DICTIONARY)
    settle(window)

    def shown():
        root = window.window.contentView()
        return ([str(x.stringValue()) for x in labels(root)],
                {str(b.title()): b for b in controls(root, AppKit.NSButton)})

    words, buttons = shown()
    assert t.DICTIONARY_NOT_TEXT.format(file="vocabulary.txt") in words
    assert t.DICTIONARY_EMPTY not in words and t.REMOVE_ALL not in buttons
    assert not buttons[t.ADD].isEnabled()   # there is nothing it could add to
    buttons[t.OPEN_FOLDER].performClick_(None)
    assert shell.events == [("folder", paths["vocab"].parent)]
    paths["vocab"].write_text("Kavya Labs\n", encoding="utf-8")
    home.refresh()   # as the app's timer does while the window is open
    words, buttons = shown()
    assert "Kavya Labs" in words and t.DICTIONARY_BACK in words
    assert t.REMOVE_ALL in buttons and t.OPEN_FOLDER not in buttons
    assert buttons[t.ADD].isEnabled()


def test_a_dictionary_from_a_newer_sayso_is_shown_and_cannot_be_changed(paths):
    paths["vocab"].write_text("# sayso: format 2\nKavya Labs\n", encoding="utf-8")
    home, app, _, _ = make(paths)
    home.refresh()
    window = build(home, app)
    window.show_tab(t.TAB_DICTIONARY)

    def shown():
        settle(window)
        root = window.window.contentView()
        changes = [b for b in controls(root, AppKit.NSButton)
                   if str(b.title()) in (t.ADD, t.REMOVE, t.REMOVE_ALL)]
        assert len(changes) == 3
        return ([str(x.stringValue()) for x in labels(root)],
                {bool(control.isEnabled()) for control in (window.add_field, *changes)})

    words, enabled = shown()
    assert words.index(t.DICTIONARY_NEWER.format(file="vocabulary.txt")) < words.index("Kavya Labs")
    assert enabled == {False}
    paths["vocab"].write_text("# sayso: format 1\nKavya Labs\n", encoding="utf-8")
    home.refresh()
    words, enabled = shown()
    assert "Kavya Labs" in words and not any("newer" in text for text in words)
    assert enabled == {True}


def test_a_dictionary_from_a_newer_sayso_with_no_word_it_can_read_is_not_called_empty(paths):
    paths["vocab"].write_text("# sayso: format 2\n", encoding="utf-8")
    home, app, _, _ = make(paths)
    home.refresh()
    window = build(home, app)
    window.show_tab(t.TAB_DICTIONARY)
    settle(window)
    words = [str(x.stringValue()) for x in labels(window.window.contentView())]
    assert t.DICTIONARY_NEWER.format(file="vocabulary.txt") in words
    assert t.DICTIONARY_EMPTY not in words


def test_a_word_that_is_being_typed_stays_while_the_list_changes(paths):
    paths["vocab"].write_text("Kavya Labs\n", encoding="utf-8")
    home, app, _, _ = make(paths)
    home.refresh()
    window = build(home, app)
    window.show_tab(t.TAB_DICTIONARY)
    settle(window)
    window.window.makeFirstResponder_(window.add_field)
    editor = window.add_field.currentEditor()
    editor.insertText_("Meera")
    home.act(m.A_REMOVE, "Kavya Labs")
    settle(window)
    assert home.words() == [] and window.add_field.currentEditor() is not None
    assert str(window.add_field.currentEditor().string()) == "Meera"


def test_the_window_opens_at_the_page_that_is_asked_for():
    from sayso.app.ui import AppKitShell

    seen = []
    shell = SimpleNamespace(_home=SimpleNamespace(show_tab=seen.append,
                                                  show=lambda: seen.append("shown")))
    AppKitShell.show_home(shell, t.TAB_DICTIONARY)
    AppKitShell.show_home(shell)   # Sayso opened again: at the page it was at
    assert seen == [t.TAB_DICTIONARY, "shown", "shown"]


def test_an_open_original_has_its_own_use_original_button_inside_its_box(paths):
    home, app, shell, _ = make(paths)
    ids = write_history(paths["history"], "Meera Iyer ko call karo.", "Chhota sa note.",
                        raw="umm meera iyer ko call karo")
    home.refresh()
    window = build(home, app)
    window.show_tab(t.TAB_HISTORY)
    settle(window)
    root = window.window.contentView()

    def use_buttons():
        return [b for b in controls(root, AppKit.NSButton) if b.title() == t.USE_ORIGINAL]

    assert use_buttons() == []   # only inside an open original
    home.act(m.A_ORIGINAL, ids[0])
    settle(window)
    (button,) = use_buttons()
    cell = button.superview()
    box = cell.box.frame()
    frame = button.frame()
    assert box.origin.x <= frame.origin.x and frame.origin.x + frame.size.width <= (
        box.origin.x + box.size.width)
    assert box.origin.y <= frame.origin.y and frame.origin.y + frame.size.height <= (
        box.origin.y + box.size.height)
    assert str(button.accessibilityLabel()).startswith(t.USE_ORIGINAL + ", ")
    button.performClick_(None)   # an action in this process: no key, no other app
    assert ("copy", "umm meera iyer ko call karo") in shell.events
    assert home.notices[t.TAB_HISTORY] == t.ORIGINAL_COPIED


def clean_up_labels(window):
    return [label for label in labels(window.window.contentView())
            if str(label.stringValue()).startswith("Clean-up ")]


def clean_up_lines(window):
    return [str(label.stringValue()) for label in clean_up_labels(window)]


def test_a_row_shows_what_clean_up_did_and_the_next_text_in_that_row_shows_its_own(paths):
    with open(paths["history"], "w", encoding="utf-8") as f:
        for i, (text, heard) in enumerate([("Pehla note.", "um pehla note"), ("Doosra note.", "doosra note"),
                                           ("Third one.", "teesra wala")]):
            f.write(json.dumps({"ts": (NOW - timedelta(minutes=i)).isoformat(), "status": "ok",
                                "refined": text, "raw": heard}) + "\n")
    home, app, _, _ = make(paths)
    home.refresh()
    window = build(home, app)
    window.show_tab(t.TAB_HISTORY)
    settle(window)
    assert clean_up_lines(window) == ["Clean-up removed: um", "Clean-up changed some words"]
    for query, lines in (("Doosra", []), ("Third", ["Clean-up changed some words"]),
                         ("Pehla", ["Clean-up removed: um"])):   # one row each time, drawn again
        home.act(m.A_SEARCH, query)
        settle(window)
        assert clean_up_lines(window) == lines, query
        cell = window.history_list.table.viewAtColumn_row_makeIfNecessary_(0, 1, True)   # 0: the day
        assert cell.note.isHidden() == (not lines), query     # and VoiceOver finds no empty line


@pytest.mark.parametrize("width", [w.MIN_WIDTH, 1040, WIDEST])
def test_the_line_about_clean_up_is_under_the_text_and_above_the_rest(paths, width):
    long_everything(paths)
    home, app, _, _ = make(paths)
    home.refresh()
    home.open_ids.update(d.id for d in home._dictations)
    window = build(home, app, width=width)
    window.show_tab(t.TAB_HISTORY)
    settle(window)
    rows = [value for kind, value in window.history_list.items if kind == "row"]
    assert [bool(row.note) for row in rows] == [True, True, True]
    for row in rows:
        g = window.history_list.geometry(row)
        assert g.note[1] >= g.body[1] + g.body[3]
        assert g.note[1] + g.note[3] <= g.box[1]
        assert (g.note[0], g.note[2]) == (g.body[0], g.body[2])   # as wide as the text
    places = {row.note: window.history_list.geometry(row).note for row in rows}
    drawn = clean_up_labels(window)
    assert drawn
    for label in drawn:
        frame = label.frame()
        assert (frame.origin.x, frame.origin.y, frame.size.width, frame.size.height
                ) == places[str(label.stringValue())]
        assert label.cell().wraps()      # a long one goes on in the next line, it is not cut


# ---- Transcribe Again ----------------------------------------------------------------------------

def every_kind_of_row(paths):
    """A long text, no original, one that failed, one that was not pasted, one without a
    recording."""
    return save(paths, {**SAID, "refined": LONG}, {"refined": "Theek hai."}, FAILED,
                {**FAILED, **SAID}, {**SAID, "audio_path": None})


def cells(window):
    """The view of each dictation on the History page."""
    rows = window.history_list
    return [rows.table.viewAtColumn_row_makeIfNecessary_(0, i, True)
            for i, (kind, _) in enumerate(rows.items) if kind == "row"]


def buttons_of(cell):
    return [str(b.title()) for b in controls(cell, AppKit.NSButton)]


def place_of(view):
    frame = view.frame()
    return frame.origin.x, frame.origin.y, frame.size.width, frame.size.height


def apart(a, b):
    return (a[0] + a[2] <= b[0] or b[0] + b[2] <= a[0] or a[1] + a[3] <= b[1]
            or b[1] + b[3] <= a[1])


def test_each_button_of_a_row_has_a_place_of_its_own_at_every_width(paths):
    first, *_ = every_kind_of_row(paths)
    home, app, _, _ = start(paths)
    home.act(m.A_ORIGINAL, first)
    window = build(home, app)
    window.show_tab(t.TAB_HISTORY)
    rows = [value for kind, value in window.history_list.items if kind == "row"]
    assert [bool(row.again) for row in rows] == [True, True, True, True, False]
    seen = set()
    for width in range(500, WIDEST, STEP):
        where = set()
        for row in rows:
            g = history_list.Geometry(row, width, window.history_list.measure)
            texts = [place for place in (g.meta, g.body, g.note, g.box) if place is not None]
            places = [place for _, place in g.buttons]
            for i, place in enumerate(places):
                assert place[0] >= 0 and place[0] + place[2] <= width, (width, row.text)
                assert place[1] >= 0 and place[1] + place[3] <= g.height, (width, row.text)
                assert all(apart(place, other) for other in texts + places[:i]), (width, row.text)
            again = dict(g.buttons).get(t.AGAIN)
            assert (again is not None) == bool(row.again)
            if again is not None and not row.failed:
                copy = dict(g.buttons)[t.COPY]
                where.add((again[1] > copy[1], again[0] == copy[0]))
        assert len(where) == 1, width   # at one width it is in the same place in every row
        seen |= where
    assert seen == {(True, True), (False, False)}   # right under Copy, or behind Delete


@pytest.mark.parametrize("width", [w.MIN_WIDTH, w.WIDTH, WIDEST])
def test_a_row_shows_the_buttons_that_it_has(paths, width):
    every_kind_of_row(paths)
    home, app, _, _ = start(paths)
    window = build(home, app, width=width)
    window.show_tab(t.TAB_HISTORY)
    window.window.setContentSize_((width, 1400))
    settle(window)
    assert [sorted(buttons_of(cell)) for cell in cells(window)] == [
        ["Copy", "Delete", "Paste", "Show Original", "Transcribe Again"],
        ["Copy", "Delete", "Paste", "Transcribe Again"],
        ["Delete", "Transcribe Again"],
        ["Copy", "Delete", "Paste", "Show Original", "Transcribe Again"],
        ["Copy", "Delete", "Paste", "Show Original"]]
    has, needs = row_heights(window)
    assert has == needs and cut_labels(window) == []
    for cell in cells(window):
        places = dict(window.history_list.geometry(cell.row).buttons)
        for button in controls(cell, AppKit.NSButton):
            assert place_of(button) == places[button.title()] and button.isEnabled()
            assert str(button.accessibilityLabel()) == f"{button.title()}, {cell.row.time}"


def test_a_dictation_that_failed_looks_unlike_one_with_text(paths):
    """And the next dictation drawn in the same place looks like a dictation again."""
    save(paths, FAILED)
    home, app, _, _ = start(paths)
    window = build(home, app)
    window.show_tab(t.TAB_HISTORY)
    settle(window)
    [cell] = cells(window)
    assert str(cell.body.stringValue()) == t.HISTORY_FAILED
    assert cell.body.textColor() == AppKit.NSColor.secondaryLabelColor()
    assert str(cell.meta.stringValue()) == cell.row.time   # no words, so no number of them
    save(paths, {**SAID, "status": "again", "refined": "Ek do teen."})
    home.refresh()
    window.reload()
    settle(window)
    [cell] = cells(window)
    assert str(cell.body.stringValue()) == "Ek do teen."
    assert cell.body.textColor() == AppKit.NSColor.labelColor()
    assert str(cell.meta.stringValue()) == f"{cell.row.time} · 3 words · Transcribed again"


def test_the_button_shows_that_it_is_at_work(paths):
    save(paths, SAID, {"refined": "Theek hai."})
    home, app, _, _ = start(paths)
    window = build(home, app)
    window.show_tab(t.TAB_HISTORY)
    settle(window)
    waiting = []
    app._run_async = waiting.append

    def again(title):
        return [b for b in controls(window.window.contentView(), AppKit.NSButton)
                if b.title() == title]

    first, _ = again("Transcribe Again")
    place, copy = place_of(first), place_of(cells(window)[0].buttons[t.COPY])
    first.performClick_(None)   # an action in this process: no key, no other app
    settle(window)
    [working] = again("Transcribing…")
    assert not working.isEnabled()
    assert (place_of(working), place_of(cells(window)[0].buttons[t.COPY])) == (place, copy)
    assert str(working.accessibilityLabel()).startswith("Transcribing…, ")
    [other] = again("Transcribe Again")
    assert other.isEnabled()
    while waiting:   # the reading, and then the page reads the file
        waiting.pop(0)()
    settle(window)
    assert again("Transcribing…") == [] and len(again("Transcribe Again")) == 2
    assert all(b.isEnabled() for b in again("Transcribe Again"))
    shown = [str(label.stringValue()) for label in labels(window.window.contentView())]
    assert t.AGAIN_DONE in shown and "Parso milte hain." in shown
    assert cut_labels(window) == []
