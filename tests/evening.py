"""One evening with Sayso on a made-up clock: a dictation, a microphone that macOS keeps after it
for as long as a test says, and what the person does then. It writes down what there is to read, five
times a second. The controller, the state, the menu, the recording bar, the restart and the
terminal's watch are the real ones. The session is a stand-in that answers a press as the real one
does (test_recorder.py and test_session.py have that one, on made-up streams)."""
from __future__ import annotations

import contextlib
import io
from dataclasses import dataclass
from itertools import groupby
from types import SimpleNamespace

from test_app_controller import granted, make

from sayso import access, cli, recorder
from sayso.app import bar_model as bm, menu_model as mm, restart
from sayso.config import Config, HistoryCfg
from sayso.original import COPIED, NO_ORIGINAL, Used
from sayso.session import PASTE_BUSY

LOOK_S = 0.2                                    # as often as the app looks (bar_model.APP_TICK_S)
PATIENCE_S = Config().audio.stall_seconds       # how long a press waits for the microphone
OK = {"status": "ok", "refined": "Kal tak bhej dena.", "injected": True}
REFUSED = {"status": "error", "code": "mic_stuck", "error": "-"}
NO_SOUND = {"status": "error", "code": "mic_no_sound", "error": "-"}
BUSY = {"status": "busy", "code": "busy"}
RESTART = mm.ACT_FIX_PREFIX + "restart"


@dataclass(frozen=True)
class Look:
    """All that there is to read at one moment."""
    time: float
    menu: tuple[str, ...]                       # the first part: the line, and what stands under it
                                                # (empty while nobody has the menu open)
    rest: tuple[tuple[str, bool], ...]          # the other commands, and whether each can be chosen
    bars: dict[str, bm.BarView]                 # the recording bar, for each setting of it
    said: str                                   # by VoiceOver


class Evening:
    """The dictation ends at 0. Every time is in seconds from there. With `knows` off, Sayso knows
    nothing of a microphone that macOS keeps: what there is to read then is the least that there has
    to be."""

    def __init__(self, monkeypatch, *, knows: bool = True, paste: str = "full",
                 history: bool = True, opens: tuple[float, ...] | None = None) -> None:
        self.start, self.now, self.next_look, self.due = 1000.0, 1000.0, 1000.0, []
        self.looks, self.ended = [], None
        self.opens = opens                      # when the menu is opened, None: it stays open
        recorder._ending.clear()
        monkeypatch.setattr(recorder, "_heard_at", float("-inf"))
        monkeypatch.setattr(recorder, "_now", lambda: self.now)
        if not knows:
            monkeypatch.setattr(recorder, "_hangs", lambda seconds: False)
        monkeypatch.setattr(restart, "time", SimpleNamespace(
            monotonic=lambda: self.now, sleep=self.sleep))
        self.session = SimpleNamespace(
            state="IDLE", recorder=SimpleNamespace(on_hold=False), stop_recording=self._stop,
            wait_idle=self._wait, injector=SimpleNamespace(settled=lambda: True))
        self.perms = perms = granted()
        cfg = Config(history=HistoryCfg(enabled=history))
        if paste != "full":                     # a Mac with macOS 27.3 (access.py)
            perms.ax, perms.limited = paste != "missing", paste == "limited"
            monkeypatch.setattr(access, "can_choose_apps", lambda: True)
        self.app, self.shell, engine, self.state, _ = make(
            perms, cfg=cfg, reopen=lambda: SimpleNamespace(stop=lambda: None))
        self.app._run_async, self.app._keys_up = lambda work: work(), lambda: True
        self.state._clock = lambda: self.now
        engine.session, engine.running = self.session, True
        engine.session_state = lambda: self.session.state
        engine.stop = lambda: setattr(self, "ended", self.time)
        self.watch, self.view = cli.MicrophoneWatch(), bm.BarView()
        self.bars = {show: bm.BarModel(show) for show in bm.SHOW_CHOICES}
        self.state.ready()

    @property
    def time(self) -> float:
        return round(self.now - self.start, 1)

    def at(self, when: float, do, *args) -> Evening:
        self.due.append((self.start + when, len(self.due), lambda: do(*args)))
        self.due.sort(key=lambda event: event[:2])
        return self

    # ---- what happens ---------------------------------------------------------------------------

    def dictation(self, record: dict | None, takes: float, hangs: float | None) -> Evening:
        """It ends now. `takes`: until its result is there. `record` None: it never ends, {}: it was
        no dictation, but Setup's Test Microphone. `hangs`: how long macOS keeps the microphone,
        None for ever."""
        def ends():
            recorder._ending["first"] = self.now
            self.session.state = "IDLE" if record == {} else "PROCESSING"
        self.at(0, ends)
        if record:
            self.at(takes, self._result, record)
        if hangs is not None:
            self.at(hangs, recorder._ending.pop, "first", None)
        return self

    def _result(self, record: dict) -> None:
        self._record(record)
        self.session.state = "IDLE"

    def _record(self, record: dict) -> None:
        self.state.observe_record(dict(record))
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            self.watch.on_record(dict(record))

    def press(self) -> None:
        """The key goes down, and stays down for a second of speech."""
        if self.session.state == "PROCESSING":
            self._record(BUSY)
        elif self.session.recorder.on_hold or recorder._hangs(recorder.REFUSE_AFTER_S):
            self._record(REFUSED)
        else:
            self.session.state = "RECORDING"
            self._ask(self.now)

    def _ask(self, since: float) -> None:
        if self.session.state != "RECORDING":
            return
        if not recorder._ending:
            recorder._heard_at = self.now
            self.at(self.time + 1.0, self._stop)
        elif self.now - since >= PATIENCE_S - 0.01:
            self.session.state = "IDLE"
            self._record(REFUSED if recorder.stuck() else NO_SOUND)
        else:
            self.at(self.time + 0.1, self._ask, since)

    def release(self) -> None:
        """The key goes up again before the microphone gave any sound."""
        self._stop()

    def esc(self) -> None:
        if self.session.state == "RECORDING":
            self.session.state = "IDLE"
            self._record({"status": "cancelled", "audio_s": 0.0})

    def combination(self) -> None:
        """A key combination opens the microphone for a moment: it is no dictation. macOS keeps the
        microphone after it."""
        self.session.state, recorder._heard_at = "RECORDING", self.now
        self.at(self.time + 0.4, self._combination_ends)

    def _combination_ends(self) -> None:
        self.session.state, recorder._ending["second"] = "IDLE", self.now

    def original(self, outcome: str = COPIED) -> None:
        """Use Original. No text field has the focus, so the words go onto the clipboard."""
        busy = self.session.state != "IDLE"
        self.session.use_original = lambda in_place: Used(PASTE_BUSY if busy else outcome, 5)
        self.app.use_original()

    def no_original(self) -> None:
        self.original(NO_ORIGINAL)

    def again(self) -> None:
        """Sayso ended by itself, and Try Again started it."""
        self.state.starting()
        self.state.ready()

    def _stop(self) -> None:
        if self.session.state != "RECORDING":
            return
        if recorder._ending:                    # the key went up, or the restart ends the press
            self.session.state = "IDLE"
            self._record({"status": "empty", "audio_s": 0.0})
            return
        self.session.state = "PROCESSING"
        self.at(self.time + 0.5, self._result, OK)

    def _wait(self, timeout: float) -> bool:
        until = self.now + timeout
        while self.session.state == "PROCESSING" and self.now < until - 0.01:
            self.sleep(0.1)
        return self.session.state != "PROCESSING"

    def click(self) -> None:
        assert "Restart Sayso" in self.looks[-1].menu
        self.app.handle(RESTART)

    def click_the_bar(self) -> None:
        """The same on the bar, where that button is on show: the pointer stays there."""
        for show, bar in self.bars.items():
            bar.hover = self.looks[-1].bars[show].action == "Restart Sayso"
        self.click()

    # ---- the clock, and what there is to read ---------------------------------------------------

    def sleep(self, seconds: float) -> None:
        until = self.now + seconds
        while self.ended is None:
            event = self.due[0][0] if self.due else float("inf")
            if min(event, self.next_look) > until + 1e-6:
                break
            if event <= self.next_look:
                self.now = max(self.now, event)
                self.due.pop(0)[2]()
            else:
                self.now, self.next_look = max(self.now, self.next_look), self.next_look + LOOK_S
                self._look()
        self.now = max(self.now, until)

    def _look(self) -> None:
        self.app.tick()
        inp = bm.read_input(self.app)
        views = {show: bar.update(inp, self.now) for show, bar in self.bars.items()}
        view = views[bm.SHOW_ALWAYS]
        said, self.view = bm.announcement(self.view, view), view
        if self.opens is not None and self.time not in self.opens:
            self.looks.append(Look(self.time, (), (), views, said))
            return
        items = self.app.menu()
        end = [i.kind for i in items].index(mm.KIND_SEPARATOR)
        self.looks.append(Look(
            self.time, tuple(i.title for i in items[:end]),
            tuple((i.title, i.enabled) for i in items[end:]), views, said))

    def until(self, end: float) -> Evening:
        self.sleep(self.start + end - self.now)
        return self

    def runs(self, what) -> list[tuple]:
        """(What there was to read, from, until) for `what` of each look, without the empty ones."""
        out = []
        for value, group in groupby(self.looks, key=what):
            times = [look.time for look in group]
            if value:
                out.append((value, times[0], round(times[-1] + LOOK_S, 1)))
        return out

    def terminal(self) -> str:
        """What `sayso run` says about the microphone now."""
        asked, out = iter((False, True)), io.StringIO()
        self.watch._over = SimpleNamespace(wait=lambda s: next(asked), is_set=lambda: False)
        with contextlib.redirect_stderr(out):
            self.watch._watch(self.session)
        return out.getvalue().strip()
