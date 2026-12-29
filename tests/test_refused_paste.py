"""From 27.3 on macOS can refuse a paste (sayso.access.before_paste). Nothing a person said may be
gone then, or give way to an older text: the dictation is in History, it is the last transcript and
Use Original knows it, as after a dictation that found no text field.

Real here: the session, the injector, the history and its file, the app's controller, state, menu and
History page, the recording bar's model and the counts. Stand-ins: the answer of macOS, the
clipboard, the keys, the microphone, the speech model and the clean-up."""
import json
import sys

import pytest

from fakes import FakeLater, FakeRefiner, FakeTranscriber, FakeTrust, build
from sayso import access, cli, config, status
from sayso.app import bar_model as bm, errors, menu_model as mm
from sayso.app.home import model as m
from sayso.app.home.home import Home
from sayso.fixcounts import FixCounts
from sayso.history import History
from sayso.inject import Injector
from sayso.original import UseOriginal
from sayso.refine.base import RefineResult
from test_app_controller import granted, history_cfg, last_items, make
from test_inject import FakeClipboard, FakePaster, FakeScheduler

OLDER, FIRST, SECOND = ("See you on Monday.", "Send the Kavya Labs report to Meera.",
                        "Call Meera at five.")
REFUSED = pytest.mark.parametrize("state, code, kind", [
    (access.LIMITED, status.COPIED_LIMITED, errors.PASTE_LIMITED),
    (access.MISSING, status.COPIED_NOT_ALLOWED, errors.PASTE_NOT_ALLOWED)])


class WithoutUm(FakeRefiner):
    """So the words before clean-up are others than the text."""

    def refine(self, text, mode):
        return RefineResult(text.removeprefix("um "), False, "", self.name)


class App:
    """Sayso on macOS 27.3, running, with full access until `mac.state` says otherwise."""

    def __init__(self, monkeypatch, folder, history=True, keep_audio_days=0):
        self.mac = FakeTrust(access.FULL)
        monkeypatch.setitem(sys.modules, "ApplicationServices", self.mac)
        self.cfg = history_cfg(folder, enabled=history)
        permissions = granted()
        permissions.accessibility_status = access.status   # as the real ones
        self.c, self.shell, engine, self.state, _ = make(permissions, cfg=self.cfg, seen=True)
        self.clipboard = FakeClipboard()
        self.paster, self.later = FakePaster(self.clipboard), FakeScheduler()
        injector = Injector(self.clipboard, self.paster, restore_clipboard=True, paste_delay_ms=750,
                            schedule=self.later, allowed=access.before_paste)
        self.history = History(self.cfg.history.path, history, keep_audio_days=keep_audio_days)
        self.counts, self.heard = FixCounts(folder / "counts.json"), FakeTranscriber()
        self.session, _ = build(history=self.history, transcriber=self.heard, refiner=WithoutUm(),
                                injector=injector, on_record=self.counts.chain(self.state.observe_record),
                                originals=UseOriginal(None, later=FakeLater(), mark=self.history.mark))
        self.home = Home(self.c, sleep=lambda _s: None)
        self.home.hide_app = lambda: None
        self.c.launch()
        engine.session, engine.session_state = self.session, lambda: self.session.state
        self.bar, self.now = bm.BarModel(bm.SHOW_ALWAYS), 0.0

    def say(self, text):
        self.heard.text = f"um {text}"
        self.session.toggle()
        self.session.toggle()
        self.later.run()   # the clipboard from before a paste is back

    def look(self):
        self.now += 1
        return self.bar.update(bm.read_input(self.c), self.now)

    def click(self, action):
        self.shell.events.clear()
        self.c.handle(action)
        return self.shell.events

    def rows(self):
        self.home.refresh()
        return [d.text for d in self.home._dictations]

    def lines(self):
        path = self.cfg.history.path
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()] \
            if path.exists() else []


@pytest.fixture
def app(macos, monkeypatch, tmp_path):
    macos(27, 3)
    return lambda **kw: App(monkeypatch, tmp_path, **kw)


@REFUSED
def test_two_refused_dictations_are_both_in_history(app, state, code, kind):
    a = app()
    a.say(OLDER)
    a.mac.state = state
    a.say(FIRST)
    a.say(SECOND)
    assert a.paster.pasted == [OLDER]              # no Command-V since
    assert sorted(a.rows()) == sorted([OLDER, FIRST, SECOND])
    assert [(r["refined"], r["status"], r.get("code"), r["injected"]) for r in a.lines()] == [
        (OLDER, "ok", None, True), (FIRST, "ok", code, False), (SECOND, "ok", code, False)]
    # Each can still be had from its row, and Paste there says why it is only a copy.
    first, = [d for d in a.home._dictations if d.text == FIRST]
    a.shell.events.clear()
    a.home.act(m.A_COPY, first.id)
    assert a.shell.events == [("copy", FIRST)]
    a.home.act(m.A_PASTE, first.id)
    assert a.clipboard.text == FIRST and a.paster.pasted == [OLDER]
    assert a.shell.events[-1] == ("alert", "Sayso", errors.make_error(kind).help)


@pytest.mark.parametrize("history", [True, False])
@REFUSED
def test_the_last_transcript_is_the_refused_one_never_an_older_text(app, state, code, kind, history):
    a = app(history=history)
    a.say(OLDER)
    a.mac.state = state
    for text in (FIRST, SECOND):
        a.say(text)
        assert a.clipboard.text == text            # for Command-V, and nothing takes it away
        assert all(item.enabled for item in last_items(a.c).values())
        a.clipboard.user_copies("something else")
        assert a.click(mm.ACT_COPY_LAST) == [("copy", text)]
        assert a.click(mm.ACT_PASTE_LAST) == [("alert", "Sayso", errors.make_error(kind).help)]
        assert a.clipboard.text == text and a.paster.pasted == [OLDER]
    assert bool(a.lines()) == history
    a.mac.state = access.FULL                      # allowed now, without a restart
    assert a.click(mm.ACT_PASTE_LAST) == [] and a.paster.pasted == [OLDER, SECOND]


@pytest.mark.parametrize("history", [True, False])
@REFUSED
def test_use_original_has_the_words_of_the_refused_one(app, state, code, kind, history):
    a = app(history=history)
    a.say(OLDER)
    a.mac.state = state
    for text in (FIRST, SECOND):
        a.say(text)
        a.c.use_original()
        # On the clipboard: there is no paste to replace.
        assert a.clipboard.text == f"um {text}" and a.paster.pasted == [OLDER]


@pytest.mark.parametrize("days", [0, 3])
@REFUSED
def test_its_recording_is_kept_as_that_of_any_other_dictation(app, state, code, kind, days):
    a = app(keep_audio_days=days)
    a.mac.state = state
    a.say(FIRST)
    line, = a.lines()
    kept = line.get("audio_path")
    assert bool(kept) == bool(days)
    assert not kept or (a.cfg.history.path.parent / kept).stat().st_size > 1000


@REFUSED
def test_the_menu_and_the_bar_say_that_it_was_only_copied_and_lead_to_the_guide(app, state, code, kind):
    a = app()
    a.look()
    a.mac.state = state
    a.say(FIRST)
    title = errors.make_error(kind).title
    assert title.startswith("Copied, not pasted: ")
    header, button = a.c.menu()[:2]
    assert (header.title, button.title) == (title, "Open Setup Guide")
    assert a.click(button.action) == ["guide"]
    view = a.look()
    assert (view.state, view.label) == (bm.ATTENTION, title)
    assert a.bar.fix_action == errors.ACTION_OPEN_GUIDE
    assert a.state.dictation_count() == 0          # the guide's Try it waits for one that lands
    a.mac.state = access.FULL
    a.c.guide.poll()                               # the guide is open: it reads that at once
    assert a.c.menu()[0].title == "Copied. Press Command-V to paste."   # the words are still there
    a.say(SECOND)
    assert a.c.menu()[0].title.startswith("Ready") and a.state.dictation_count() == 1


@REFUSED
def test_it_does_not_count_as_a_paste_that_was_said_again(app, state, code, kind):
    a = app()
    a.mac.state = state
    a.say(FIRST)
    a.say(FIRST)
    assert a.counts.load()["total"] == {"pasted": 0, "fixed": 0}
    a.mac.state = access.FULL
    a.say(FIRST)
    assert a.counts.load()["total"] == {"pasted": 1, "fixed": 0}


@REFUSED
def test_sayso_last_has_it_too(app, monkeypatch, capsys, state, code, kind):
    a = app()
    a.say(OLDER)
    a.mac.state = state
    a.say(FIRST)
    written = []
    monkeypatch.setattr(cli, "MacClipboard", lambda: type("C", (), {"write": staticmethod(written.append)}))
    assert cli.main(["last", "--config", str(config.DEFAULT_CONFIG_PATH), "--set",
                     f"history.path={a.cfg.history.path}"]) == 0
    assert written == [FIRST] and capsys.readouterr().out.strip() == FIRST


def test_when_sayso_starts_again_meanwhile_the_bar_says_copied_and_the_start_goes_on(app):
    """No error of a dictation may hold up a start (AppState.fail)."""
    a = app()
    a.look()
    a.session.toggle()
    a.look()
    a.mac.state = access.LIMITED
    a.state.starting()
    a.heard.text = f"um {FIRST}"
    a.session.toggle()
    assert a.state.snapshot().error is None and a.state.snapshot().phase == "starting"
    assert a.look().label == "Copied. Press Command-V to paste" and a.rows() == [FIRST]
