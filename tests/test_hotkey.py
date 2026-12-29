import sys

import pytest
from pynput import keyboard
from pynput.keyboard import Key, KeyCode

from fakes import FakeTrust
from helpers import wait_until
from sayso import access, hotkey
from sayso.dispatch import SessionDispatcher
from sayso.hotkey import (
    TAP_DISABLED_BY_TIMEOUT,
    TAP_DISABLED_BY_USER_INPUT,
    ChosenAppsOnlyError,
    HoldTracker,
    HotkeyPermissionError,
    TapRecovery,
    _listen,
    arming_error,
    build_listener,
    canonical,
    hold_on_press,
    hold_tracker,
    parse_chord,
    recovering,
    run_hotkey_loop,
    toggle_bindings,
    CancelWatch,
)


class SessionSpy:
    def __init__(self):
        self.calls = []
        self.toggle_aborts = []

    def toggle(self, abort_if=None):
        self.calls.append("toggle")
        self.toggle_aborts.append(abort_if)

    def cancel(self):
        self.calls.append("cancel")

    def start_recording(self, abort_if=None):
        self.calls.append("start")

    def stop_recording(self):
        self.calls.append("stop")


def test_parse_chord_default_matches_delivered_keys():
    keys = parse_chord("<ctrl>+<shift>+<space>")
    assert keys == {canonical(Key.ctrl), canonical(Key.shift), canonical(Key.space)}
    assert canonical(Key.ctrl_l) in keys and canonical(Key.shift_r) in keys


def test_parse_chord_letter():
    keys = parse_chord("<cmd>+d")
    assert canonical(Key.cmd) in keys and canonical(KeyCode.from_char("d")) in keys
    assert canonical(KeyCode(char="D", vk=2)) in keys  # a real press carries a vk and may be upper-case


def test_canonical_bridges_parse_and_listener_forms():
    assert canonical(Key.space) in parse_chord("<space>")
    assert canonical(Key.esc) in parse_chord("<esc>")
    assert canonical(Key.ctrl_r) == canonical(Key.ctrl) == Key.ctrl
    assert len({canonical(Key.space), canonical(Key.space)}) == 1  # same hash, not just ==


def test_hold_tracker_starts_on_full_chord_and_stops_on_any_release():
    ev = []
    ht = HoldTracker(parse_chord("<ctrl>+<space>"), on_start=lambda: ev.append("s"), on_stop=lambda: ev.append("e"))
    ht.press(Key.ctrl)
    assert ev == []
    ht.press(Key.space)
    assert ev == ["s"]
    ht.press(Key.space)      # key repeat must not restart
    assert ev == ["s"]
    ht.release(Key.ctrl)
    assert ev == ["s", "e"]
    ht.release(Key.space)
    assert ev == ["s", "e"]  # only one stop


def test_hold_tracker_normalises_left_right_modifiers():
    ev = []
    ht = HoldTracker(parse_chord("<ctrl>+<space>"), on_start=lambda: ev.append("s"), on_stop=lambda: ev.append("e"))
    ht.press(Key.ctrl_l)
    ht.press(Key.space)
    assert ev == ["s"]
    ht.release(Key.ctrl_r)
    assert ev == ["s", "e"]


def test_toggle_bindings_map_chord_to_toggle_and_esc_to_cancel():
    s = SessionSpy()
    bindings = toggle_bindings("<ctrl>+<shift>+<space>", s)
    assert set(bindings) == {"<ctrl>+<shift>+<space>", "<esc>"}
    bindings["<ctrl>+<shift>+<space>"]()
    bindings["<esc>"]()
    assert s.calls == ["toggle", "cancel"]
    for chord in bindings:
        keyboard.HotKey.parse(chord)  # every binding must be parseable by pynput


def test_hold_tracker_for_session_uses_explicit_start_and_stop():
    s = SessionSpy()
    ht = hold_tracker("<ctrl>+<space>", s)
    ht.press(Key.ctrl)
    ht.press(Key.space)
    ht.release(Key.space)
    assert s.calls == ["start", "stop"]


def test_hold_mode_cancels_on_esc_and_still_feeds_the_tracker():
    """Hold mode had no cancel at all, while the ready line and the docs both said Esc
    cancels. Esc is not a chord key, so the tracker must be unaffected by it."""
    s = SessionSpy()
    ht = hold_tracker("<ctrl>+<space>", s)
    on_press = hold_on_press(ht, s)
    on_press(Key.esc)
    assert s.calls == ["cancel"]
    on_press(Key.ctrl)
    on_press(Key.space)
    assert s.calls == ["cancel", "start"]
    on_press(Key.esc)          # cancel mid-recording
    ht.release(Key.space)
    assert s.calls == ["cancel", "start", "cancel", "stop"]


def test_hold_on_press_passes_every_other_key_straight_through():
    seen = []
    ht = HoldTracker(parse_chord("<ctrl>+<space>"), on_start=lambda: None, on_stop=lambda: None)
    ht.press = seen.append
    s = SessionSpy()
    on_press = hold_on_press(ht, s)
    on_press(KeyCode.from_char("a"))
    on_press(Key.ctrl_l)
    assert seen == [KeyCode.from_char("a"), Key.ctrl_l]
    assert s.calls == []


def test_run_hotkey_loop_rejects_unknown_mode_without_opening_a_listener():
    with pytest.raises(ValueError, match="unknown hotkey mode: hodl"):
        run_hotkey_loop("<ctrl>+<space>", "hodl", SessionSpy())


class FakeListener:
    """Stands in for a pynput listener: IS_TRUSTED plus the darwin run loop handle."""

    def __init__(self, trusted=True, loop="cfrunloop"):
        self.IS_TRUSTED = trusted
        self._loop = loop


def test_arming_error_reports_a_listener_that_never_armed():
    assert arming_error(FakeListener()) is None
    assert arming_error(object()) is None  # a platform without either attribute is assumed armed
    untrusted = arming_error(FakeListener(trusted=False))
    no_tap = arming_error(FakeListener(loop=None))  # trusted, but CGEventTapCreate returned None
    for msg in (untrusted, no_tap):
        assert "Accessibility" in msg and "Input Monitoring" in msg and "Secure Keyboard Entry" in msg


@pytest.mark.parametrize("version, setting", [
    ((26, 0), "Accessibility"), ((27, 0), "Device Control and Data Access"),
    ((27, 3), "System & App Protection Override (choose Override System Protections, not Choose Apps)"),
])
def test_the_hint_names_the_setting_as_this_macos_does(macos, version, setting):
    macos(*version)
    assert arming_error(FakeListener(trusted=False)) == (
        f"hotkey never armed: grant this terminal app {setting} and Input Monitoring in System "
        "Settings > Privacy & Security, turn off Secure Keyboard Entry, then restart the terminal.")


class RunningListener(FakeListener):
    """One that `_listen` can enter: it is up at once, and `join` returns as when it ends."""

    def __init__(self, **kw):
        super().__init__(**kw)
        self.entered = self.joined = 0

    def __enter__(self):
        self.entered += 1
        return self

    def __exit__(self, *_exc):
        return False

    def join(self):
        self.joined += 1


@pytest.mark.parametrize("version, state, starts", [
    ((27, 3), access.FULL, True), ((27, 3), access.LIMITED, False),
    ((27, 2), access.LIMITED, True),   # no such Mac: only that the new question is not asked there
])
def test_with_chosen_apps_only_sayso_does_not_start_and_says_that_it_could_not_paste(
        macos, monkeypatch, version, state, starts):
    macos(*version)
    monkeypatch.setitem(sys.modules, "ApplicationServices", FakeTrust(state))
    listener = RunningListener()
    if starts:
        _listen(listener)
    else:
        with pytest.raises(ChosenAppsOnlyError) as refused:
            _listen(listener)
        assert str(refused.value) == (
            "not started: your terminal app is allowed for chosen apps only, and with that Sayso "
            "cannot paste. System Settings > Privacy & Security > System & App Protection Override: "
            "remove your terminal app, add it again, choose Override System Protections, not Choose "
            "Apps, then restart it.")
        assert isinstance(refused.value, HotkeyPermissionError)   # `sayso run` prints it and ends
    assert listener.entered == listener.joined == starts


def test_a_missing_permission_is_still_a_listener_that_never_armed(macos, monkeypatch):
    macos(27, 3)
    monkeypatch.setitem(sys.modules, "ApplicationServices", FakeTrust(access.MISSING))
    with pytest.raises(HotkeyPermissionError, match="hotkey never armed: grant this terminal app") as e:
        _listen(RunningListener(trusted=False))
    assert not isinstance(e.value, ChosenAppsOnlyError)


# ---- event tap recovery ----------------------------------------------------------------------


class FakeQuartzListener:
    """Stands in for pynput's darwin listener: a tap factory plus the message handler.

    No real listener is ever opened in these tests; opening one needs the Accessibility grant
    and would install a live system-wide event tap."""

    def __init__(self):
        self.handled = []
        self.taps = 0

    def _create_event_tap(self):
        self.taps += 1
        return f"tap-{self.taps}"

    def _handle_message(self, proxy, event_type, event, refcon, injected):
        self.handled.append(event_type)
        return "delivered"


class RecoveringFake(TapRecovery, FakeQuartzListener):
    pass


def test_ordinary_events_still_reach_the_backend_handler():
    lst = RecoveringFake()
    assert lst._handle_message("proxy", 10, "event", None, False) == "delivered"
    assert lst.handled == [10]


def test_system_events_never_reach_the_backend():
    """The volume and play keys, and Caps Lock a second time: see SYSTEM_EVENT. One that cannot be
    read is no key."""
    lst = RecoveringFake()
    assert lst._handle_message("proxy", hotkey.SYSTEM_EVENT, "event", None, False) is None
    assert lst.handled == []


@pytest.mark.parametrize("event_type, why", [(TAP_DISABLED_BY_TIMEOUT, "callback too slow"),
                                            (TAP_DISABLED_BY_USER_INPUT, "user input")])
def test_a_disabled_tap_is_re_enabled_and_the_event_is_dropped(monkeypatch, capsys, event_type, why):
    """macOS disables a tap whose callback overran and pynput never re-arms it; that is the
    hotkey that works once and then dies."""
    enabled = []
    monkeypatch.setattr(hotkey, "enable_tap", enabled.append)
    lst = RecoveringFake()
    tap = lst._create_event_tap()          # what pynput's _run does before the loop
    assert lst._handle_message("proxy", event_type, "event", None, False) is None
    assert enabled == [tap]                # the tap it actually created, re-armed
    assert lst.handled == []               # and not passed on as a stray key event
    assert capsys.readouterr().err == f"macOS disabled the hotkey tap ({why}); re-enabled it\n"


def test_a_disable_before_any_tap_was_created_says_so_rather_than_claiming_a_re_enable(
        monkeypatch, capsys):
    monkeypatch.setattr(hotkey, "enable_tap", lambda tap: pytest.fail("no tap to re-enable"))
    lst = RecoveringFake()
    assert lst._handle_message("proxy", TAP_DISABLED_BY_TIMEOUT, "event", None, False) is None
    assert capsys.readouterr().err == (
        "macOS disabled the hotkey tap (callback too slow); no tap handle to re-enable, "
        "press Ctrl+C and restart\n")


def test_a_failing_re_enable_never_reaches_pynputs_emitter_and_is_reported_as_a_failure(
        monkeypatch, capsys):
    """An exception here would be handed to pynput's _emitter, which stops the listener: the
    exact outcome this class exists to prevent. It must still not claim the tap came back."""
    def boom(tap):
        raise RuntimeError("Quartz said no")

    monkeypatch.setattr(hotkey, "enable_tap", boom)
    lst = RecoveringFake()
    lst._create_event_tap()
    assert lst._handle_message("proxy", TAP_DISABLED_BY_TIMEOUT, "event", None, False) is None
    assert capsys.readouterr().err == (
        "macOS disabled the hotkey tap (callback too slow); re-enabling it failed (RuntimeError), "
        "press Ctrl+C and restart\n")


def test_recovering_wraps_a_quartz_listener_and_leaves_others_alone():
    wrapped = recovering(FakeQuartzListener)
    assert issubclass(wrapped, TapRecovery) and issubclass(wrapped, FakeQuartzListener)
    assert recovering(FakeQuartzListener) is wrapped  # one class per listener class, not per call

    class NoTap:
        pass

    assert recovering(NoTap) is NoTap


@pytest.mark.parametrize("mode", ["toggle", "hold"])
def test_build_listener_recovers_its_tap(mode):
    """Constructed, never started: pynput creates the tap in _run, not in __init__."""
    d = SessionDispatcher(SessionSpy(), start=False)
    listener = build_listener("<ctrl>+<space>", mode, d)
    assert isinstance(listener, TapRecovery)
    assert isinstance(listener, keyboard.Listener)


def test_build_listener_binds_the_dispatcher_not_the_session():
    """The session must never be called from the tap callback; only the dispatcher may be."""
    s = SessionSpy()
    d = SessionDispatcher(s, start=False)
    jobs = []
    d.submit = jobs.append   # keep the jobs instead of running them
    listener = build_listener("<ctrl>+<space>", "toggle", d)
    actions = [hk._on_activate for hk in listener._hotkeys]
    assert s.toggle not in actions and s.cancel not in actions
    for action in actions:
        action()             # what the tap thread does
    assert s.calls == []     # nothing reached the session on the tap thread
    for job in jobs:
        job()
    assert sorted(s.calls) == ["cancel", "toggle"]


def test_toggle_mode_esc_can_cut_the_wait_for_the_microphone():
    """Review N2: toggle mode passes an Esc check too, snapshotted at the press, so an Esc while
    the device is still opening (or before its first block) is not stuck behind the wait."""
    s = SessionSpy()
    d = SessionDispatcher(s, start=False)
    jobs = []
    d.submit = jobs.append
    cancels = CancelWatch()
    bindings = toggle_bindings("<ctrl>+<space>", d, cancels)
    bindings["<ctrl>+<space>"]()
    jobs.pop(0)()
    abort = s.toggle_aborts[-1]
    assert abort is not None and abort() is False
    bindings["<esc>"]()        # counted on the listener thread, before the queued cancel runs
    assert abort() is True
    jobs.pop(0)()
    assert s.calls == ["toggle", "cancel"]


# ---- auto mode: tap to lock, hold to talk -----------------------------------------------------


class AutoSessionSpy:
    """A session as the binding sees it: a state to read, three calls, and an idle callback."""

    def __init__(self):
        self.state = "IDLE"
        self.calls = []
        self.aborters = []
        self.on_idle = None
        self.quiet = []
        self.abort_ifs = []

    def start_recording(self, quiet_if=None, defer_cue=False, abort_if=None):
        self.calls.append("start")
        self.abort_ifs.append(abort_if)
        self.quiet.append(quiet_if)
        self.state = "RECORDING"

    def start_cue(self, quiet_if=None):
        if self.state == "RECORDING" and not (quiet_if is not None and quiet_if()):
            self.calls.append("cue")

    def discard(self):
        self.calls.append("discard")
        self.state = "IDLE"

    def stop_recording(self, post_release_ms=None, should_abort=None):
        self.calls.append(("stop", post_release_ms))
        self.aborters.append(should_abort)
        self.state = "PROCESSING"

    def cancel(self):
        self.calls.append("cancel")
        self.state = "IDLE"

    def busy_press(self):
        self.calls.append("busy")

    def finish(self):
        """What the real Session's worker does in its finally: back to IDLE, then on_idle."""
        self.state = "IDLE"
        if self.on_idle is not None:
            self.on_idle()


class InlineDispatcher:
    """Runs each job as it is submitted, so an effect's path is observable without a thread."""

    def __init__(self, session):
        self.session = session
        self.jobs = []

    def submit(self, fn):
        self.jobs.append(fn)
        fn()

    def cancel(self):
        self.submit(self.session.cancel)


class QueueingDispatcher(InlineDispatcher):
    """Keeps jobs instead of running them: proves the tap callback touches no session."""

    def submit(self, fn):
        self.jobs.append(fn)


class FakeAutoListener:
    """Stands in for pynput's Listener. No test may open a real one."""

    def __init__(self, on_press=None, on_release=None):
        self.on_press, self.on_release = on_press, on_release


class FakeClock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t

    def at_ms(self, ms):
        self.t = ms / 1000.0
        return self


def auto_cfg(**audio):
    """Config defaults, except no post-release buffer unless asked: these timelines read the
    stop call itself. The shipped default buffer has its own test."""
    from dataclasses import replace

    from sayso.config import Config

    cfg = Config()
    audio.setdefault("post_release_ms", 0)
    return replace(cfg, audio=replace(cfg.audio, **audio))


def auto_setup(dispatcher_cls=InlineDispatcher, cfg=None, **kw):
    session = AutoSessionSpy()
    dispatcher = dispatcher_cls(session)
    clock = FakeClock()
    binding = hotkey.auto_binding("<ctrl>+<space>", session, dispatcher, cfg or auto_cfg(),
                                  clock=clock, listener_factory=FakeAutoListener,
                                  tick_seconds=None, **kw)
    return binding, session, clock, dispatcher


def chord_down(binding, clock, at_ms):
    clock.at_ms(at_ms)
    binding.on_press(Key.ctrl)
    binding.on_press(Key.space)


def chord_up(binding, clock, at_ms, key=Key.space):
    clock.at_ms(at_ms)
    binding.on_release(key)


def test_auto_tap_starts_a_locked_recording_that_the_next_tap_stops():
    b, s, clock, _ = auto_setup()
    chord_down(b, clock, 0)
    assert s.calls == ["start"]
    chord_up(b, clock, 120)                  # under the 300 ms threshold: a tap
    assert s.calls == ["start"]              # still running, hands-free
    b.tick()
    assert s.calls == ["start"]
    chord_down(b, clock, 5000)
    assert s.calls == ["start", ("stop", 0)]  # a deliberate tap gets no post-release buffer


def test_auto_hold_stops_a_grace_after_the_release_with_the_configured_buffer():
    b, s, clock, _ = auto_setup(cfg=auto_cfg(post_release_ms=250))
    chord_down(b, clock, 0)
    chord_up(b, clock, 400)                  # past the threshold: push-to-talk
    assert s.calls == ["start"]              # nothing yet: the grace has to run out first
    clock.at_ms(430)
    b.tick()
    assert s.calls == ["start"]
    clock.at_ms(460)
    b.tick()
    assert s.calls == ["start", ("stop", 250)]


def test_a_regrab_inside_the_grace_does_not_end_the_sentence():
    b, s, clock, _ = auto_setup()
    chord_down(b, clock, 0)
    chord_up(b, clock, 400)
    chord_down(b, clock, 410)                # the chord is back down inside the grace
    clock.at_ms(600)
    b.tick()
    assert s.calls == ["start"]              # no stop at all
    chord_up(b, clock, 1000)
    clock.at_ms(1100)
    b.tick()
    assert s.calls == ["start", ("stop", 0)]


def test_a_press_during_processing_is_dropped_with_a_busy_cue():
    """The old design remembered it and replayed it once the dictation landed, so a whole
    hold-to-talk made during a long transcription came back as a locked recording."""
    b, s, clock, _ = auto_setup()
    chord_down(b, clock, 0)
    chord_up(b, clock, 400)
    clock.at_ms(460)
    b.tick()
    assert s.state == "PROCESSING" and s.calls == ["start", ("stop", 0)]
    chord_down(b, clock, 800)                # the user starts the next sentence straight away
    clock.at_ms(1500)
    b.tick()
    chord_up(b, clock, 2500)                 # a whole hold, made while it was transcribing
    clock.at_ms(2600)
    b.tick()
    assert s.calls == ["start", ("stop", 0), "busy"]   # said busy once, started nothing
    assert b.machine.state == "IDLE"
    s.finish()                               # the worker is done: Session.on_idle fires
    assert s.calls == ["start", ("stop", 0), "busy"]   # nothing replayed
    assert s.state == "IDLE"
    chord_down(b, clock, 3000)               # the next press is an ordinary start
    assert s.calls[-1] == "start"


def test_a_tap_during_processing_never_becomes_a_hands_free_recording():
    b, s, clock, _ = auto_setup()
    chord_down(b, clock, 0)
    chord_up(b, clock, 400)
    clock.at_ms(460)
    b.tick()
    chord_down(b, clock, 800)
    chord_up(b, clock, 860)                  # a tap, which would lock
    s.finish()
    assert s.calls == ["start", ("stop", 0), "busy"] and s.state == "IDLE"


def test_the_default_config_buffers_a_hold_release_by_150_ms():
    from sayso.config import Config

    b, s, clock, _ = auto_setup(cfg=Config())
    chord_down(b, clock, 0)
    chord_up(b, clock, 400)
    clock.at_ms(460)
    b.tick()
    assert s.calls == ["start", ("stop", 150)]


def test_esc_cancels_and_resets_the_machine():
    b, s, clock, _ = auto_setup()
    chord_down(b, clock, 0)
    chord_up(b, clock, 400)                  # a stop is now pending
    clock.at_ms(420)
    b.on_press(Key.esc)
    assert s.calls == ["start", "cancel"]
    clock.at_ms(500)
    b.tick()
    assert s.calls == ["start", "cancel"]    # the pending stop died with the recording
    chord_down(b, clock, 600)                # and the next gesture is a clean one
    assert s.calls == ["start", "cancel", "start"]


def test_the_tap_callback_only_queues_and_never_touches_the_session():
    """The rule the whole hotkey layer is built on: this call is the CGEventTap callback."""
    b, s, clock, d = auto_setup(dispatcher_cls=QueueingDispatcher)
    chord_down(b, clock, 0)
    b.on_press(Key.esc)
    chord_up(b, clock, 400)
    assert s.calls == []
    assert len(d.jobs) == 3                  # press, cancel, release: queued, in order
    for job in d.jobs:
        job()
    assert s.calls == ["start", "cancel"]    # the release of a cancelled gesture does nothing


def test_an_incomplete_chord_starts_nothing():
    b, s, clock, _ = auto_setup()
    clock.at_ms(0)
    b.on_press(Key.ctrl)
    b.on_press(KeyCode.from_char("a"))
    b.on_release(Key.ctrl)
    assert s.calls == []


def test_the_binding_hangs_its_replay_hook_on_the_session():
    b, s, _, _ = auto_setup()
    assert s.on_idle == b.session_idle


def test_build_listener_for_auto_mode_recovers_its_tap_and_owns_a_binding():
    """Constructed, never started: pynput creates the tap in _run, not in __init__."""
    s = AutoSessionSpy()
    d = SessionDispatcher(s, start=False)
    listener = build_listener("<ctrl>+<space>", "auto", d, session=s, cfg=auto_cfg())
    assert isinstance(listener, TapRecovery) and isinstance(listener, keyboard.Listener)
    assert isinstance(listener.auto_binding, hotkey.AutoBinding)
    listener.auto_binding.close()


def test_build_listener_for_auto_mode_refuses_the_dispatcher_alone():
    d = SessionDispatcher(AutoSessionSpy(), start=False)
    with pytest.raises(ValueError, match="auto mode needs the session"):
        build_listener("<ctrl>+<space>", "auto", d)


def test_auto_is_a_known_mode_and_the_machine_takes_its_timings_from_the_config():
    from dataclasses import replace

    assert "auto" in hotkey.HOTKEY_MODES
    cfg = auto_cfg()
    cfg = replace(cfg, hotkey=replace(cfg.hotkey, hold_threshold_ms=500, release_grace_ms=20))
    b, _, _, _ = auto_setup(cfg=cfg)
    assert b.machine.threshold_ms == 500 and b.machine.grace_ms == 20


def test_the_ticker_runs_only_while_a_stop_is_pending():
    b, s, clock, d = auto_setup()
    assert not b._pending.is_set()
    chord_down(b, clock, 0)
    assert not b._pending.is_set()           # nothing to time while the chord is down
    chord_up(b, clock, 400)
    assert b._pending.is_set()
    clock.at_ms(500)
    b.tick()
    assert not b._pending.is_set()           # the stop landed; back to costing nothing


def test_the_real_ticker_delivers_the_pending_stop_and_then_parks():
    """The one test with a live ticker thread: the grace is useless if nobody ever asks."""
    import time

    session = AutoSessionSpy()
    dispatcher = InlineDispatcher(session)
    clock = FakeClock()
    b = hotkey.auto_binding("<ctrl>+<space>", session, dispatcher, auto_cfg(), clock=clock,
                            listener_factory=FakeAutoListener, tick_seconds=0.001)
    try:
        chord_down(b, clock, 0)
        chord_up(b, clock, 400)
        clock.at_ms(500)                      # past the grace, on the synthetic clock
        deadline = time.monotonic() + 5
        while session.state != "PROCESSING" and time.monotonic() < deadline:
            time.sleep(0.005)
        assert session.calls == ["start", ("stop", 0)]
        assert not b._pending.is_set()        # and it goes back to parked, not spinning
    finally:
        b.close()
    b._ticker.join(5)
    assert not b._ticker.is_alive()


# ---- Esc against a real dispatcher, with a buffer in the way -----------------------------------


def buffered_cfg(post_release_ms):
    from dataclasses import replace

    cfg = auto_cfg()
    return replace(cfg, audio=replace(cfg.audio, post_release_ms=post_release_ms))


def test_esc_reaches_the_session_while_a_buffered_stop_is_holding_the_dispatcher():
    """The buffer sleeps on the dispatcher's only worker, which is the thread the queued cancel
    has to run on. Without a signal that outruns the queue, Esc arrives after the paste."""
    import time

    from fakes import build as build_session

    # A buffer far longer than the wait below: Esc outrunning the queue means the cancel lands
    # well inside it, and without that signal it could only land after the buffer ran out.
    cfg = buffered_cfg(3000)
    session, parts = build_session(cfg=cfg)
    dispatcher = SessionDispatcher(session)
    binding = hotkey.auto_binding("<ctrl>+<space>", session, dispatcher, cfg,
                                  listener_factory=FakeAutoListener)
    try:
        binding.on_press(Key.ctrl)
        binding.on_press(Key.space)
        assert wait_until(lambda: session.state == "RECORDING")
        time.sleep(0.35)                      # past the 300 ms threshold: push-to-talk
        binding.on_release(Key.space)
        time.sleep(0.11)                      # 50 ms grace, then ~50 ms into the 3 s buffer
        binding.on_press(Key.esc)
        # Under the buffer (3 s) with room to spare for a slow runner; a cancel queued behind
        # the buffer would only arrive after it, so this timeout is the "outran the queue" bound.
        assert wait_until(lambda: any(r["status"] == "cancelled"
                                      for r in parts["history"].records), timeout=2.0)
        assert parts["injector"].texts == []  # nothing was transcribed, nothing was pasted
        assert session.state == "IDLE"
    finally:
        binding.close()
        dispatcher.close()


class BufferingSessionSpy(AutoSessionSpy):
    """Sleeps the buffer inside stop_recording, exactly where the real Session sleeps it."""

    def stop_recording(self, post_release_ms=None, should_abort=None):
        import time

        self.calls.append("stop-begin")
        self.aborters.append(should_abort)
        if post_release_ms:
            time.sleep(post_release_ms / 1000.0)  # still RECORDING, as the real one is
        self.calls.append("stop-end")
        self.state = "PROCESSING"


def test_a_chord_press_during_the_buffer_cannot_start_a_recording_out_of_order():
    """Everything the binding does runs on the one worker, so a press that lands inside the
    buffer waits its turn and is then read against a session that is already PROCESSING, which
    drops it as busy."""
    import time

    session = BufferingSessionSpy()
    dispatcher = SessionDispatcher(session)
    binding = hotkey.auto_binding("<ctrl>+<space>", session, dispatcher, buffered_cfg(150),
                                  listener_factory=FakeAutoListener)
    try:
        binding.on_press(Key.ctrl)
        binding.on_press(Key.space)
        assert wait_until(lambda: session.calls == ["start"])
        time.sleep(0.35)
        binding.on_release(Key.space)
        assert wait_until(lambda: "stop-begin" in session.calls)
        binding.on_press(Key.space)           # the next sentence, begun inside the buffer
        binding.on_release(Key.space)
        assert wait_until(lambda: "stop-end" in session.calls)
        time.sleep(0.05)
        # No second start: the press waited its turn, found the dictation PROCESSING, and was
        # dropped as busy.
        assert session.calls == ["start", "stop-begin", "stop-end", "busy"]
        session.finish()                      # the dictation lands; nothing is replayed
        time.sleep(0.05)
        assert session.calls[-1] == "busy"
    finally:
        binding.close()
        dispatcher.close()


def test_a_locked_recording_ended_by_the_session_lets_the_next_tap_record():
    """A silent microphone ends the recording with no gesture of ours. A binding still holding
    the lock would spend the user's next tap stopping something that is already over."""
    from fakes import StalledRecorder, build as build_session

    session, parts = build_session(recorder=StalledRecorder(elapsed_seconds=0.8,
                                                            seconds_recorded=0))
    dispatcher = InlineDispatcher(session)
    clock = FakeClock()
    binding = hotkey.auto_binding("<ctrl>+<space>", session, dispatcher, auto_cfg(),
                                  clock=clock, listener_factory=FakeAutoListener,
                                  tick_seconds=None)
    chord_down(binding, clock, 0)
    chord_up(binding, clock, 120)                       # a tap: the machine is LOCKED
    assert binding.machine.state == "LOCKED"
    session.stop_recording()                            # what the duration cap's on_limit does
    assert parts["history"].records[-1]["status"] == "error"
    assert binding.machine.state == "IDLE"              # on_idle reached the machine
    chord_down(binding, clock, 3000)
    assert parts["recorder"].started == 2               # a new recording, not a dead tap


def test_the_tick_is_timestamped_when_it_is_queued_not_when_it_runs():
    """A queue that is busy would otherwise stretch the release grace by its own length."""
    b, s, clock, d = auto_setup(dispatcher_cls=QueueingDispatcher)
    chord_down(b, clock, 0)
    chord_up(b, clock, 400)
    clock.at_ms(460)
    b.tick()                                  # the grace has elapsed as of now
    clock.at_ms(100_000)                      # the queue drains much later
    for job in d.jobs:
        job()
    assert s.calls == ["start", ("stop", 0)]
    assert b.machine.state == "IDLE"


# ---- hold mode gets the same buffer, and the same way out of it --------------------------------


class BufferSpy:
    """A dispatcher-shaped double that records what the buffer was asked for."""

    def __init__(self):
        self.calls = []
        self.aborters = []

    def start_recording(self, abort_if=None):
        self.calls.append("start")

    def stop_recording(self, post_release_ms=None, should_abort=None):
        self.calls.append(("stop", post_release_ms))
        self.aborters.append(should_abort)

    def cancel(self):
        self.calls.append("cancel")


def test_cancel_watch_answers_for_the_generation_it_was_asked_about():
    watch = hotkey.CancelWatch()
    abort = watch.aborter()
    assert abort() is False
    watch.request()
    assert abort() is True
    assert watch.aborter()() is False       # a later wait starts from the count as it stands now


def test_hold_mode_passes_the_configured_buffer_and_a_live_abort_predicate():
    """A hold release is a push-to-talk release, so it clips the last word the same way."""
    spy, watch = BufferSpy(), hotkey.CancelWatch()
    tracker = hold_tracker("<ctrl>+<space>", spy, 250, watch)
    tracker.press(Key.ctrl)
    tracker.press(Key.space)
    tracker.release(Key.space)
    assert spy.calls == ["start", ("stop", 250)]
    abort = spy.aborters[0]
    assert abort() is False
    watch.request()
    assert abort() is True


def test_hold_mode_counts_esc_on_the_listener_thread_before_it_queues_the_cancel():
    spy, watch = BufferSpy(), hotkey.CancelWatch()
    tracker = hold_tracker("<ctrl>+<space>", spy, 250, watch)
    abort = watch.aborter()
    hold_on_press(tracker, spy, watch)(Key.esc)
    assert abort() is True                  # a buffer already sleeping can see this
    assert spy.calls == ["cancel"]          # and the real cancel is still the queued job


def test_hold_mode_without_a_buffer_is_the_call_it_always_was():
    spy = BufferSpy()
    tracker = hold_tracker("<ctrl>+<space>", spy)
    tracker.press(Key.ctrl)
    tracker.press(Key.space)
    tracker.release(Key.space)
    assert spy.calls == ["start", ("stop", None)]


def test_build_listener_for_hold_takes_the_buffer_from_the_config():
    spy = BufferSpy()
    listener = build_listener("<ctrl>+<space>", "hold", spy, cfg=buffered_cfg(400))
    listener.on_press(Key.ctrl)
    listener.on_press(Key.space)
    listener.on_release(Key.space)
    assert spy.calls == ["start", ("stop", 400)]
    assert spy.aborters[0]() is False


class HoldSessionDouble:
    """A Session for the hold path, with the real `stop_recording` signature (asserted below)."""

    def __init__(self):
        self.calls = []
        self.state = "IDLE"

    def toggle(self):
        self.calls.append("toggle")

    def cancel(self):
        self.calls.append("cancel")

    def start_recording(self, abort_if=None):
        self.calls.append("start")
        self.state = "RECORDING"

    def stop_recording(self, post_release_ms=None, should_abort=None):
        self.calls.append(("stop", post_release_ms, should_abort))
        self.state = "PROCESSING"


def test_the_hold_double_keeps_the_signature_it_is_standing_in_for():
    """Widening a double to match a call is how the dispatcher's dropped arguments went
    unnoticed: the doubles accepted them and the real wrapper in between did not."""
    import inspect

    from sayso.session import Session

    def shape(fn):
        return [(p.name, p.kind, p.default) for p in inspect.signature(fn).parameters.values()]

    assert shape(HoldSessionDouble.stop_recording) == shape(Session.stop_recording)


def test_hold_mode_through_the_production_path_forwards_the_buffer_to_the_session():
    """The whole chain as `run` builds it: build_listener, a real SessionDispatcher, a real
    HoldTracker. A wrapper that dropped the new arguments raises on the listener thread, which
    stops the listener and ends dictation for the session, and nothing else would report it."""
    session = HoldSessionDouble()
    dispatcher = SessionDispatcher(session)
    try:
        listener = build_listener("<ctrl>+<space>", "hold", dispatcher, cfg=buffered_cfg(100))
        listener.on_press(Key.ctrl)
        listener.on_press(Key.space)
        listener.on_release(Key.space)
        assert wait_until(lambda: len(session.calls) == 2)
        assert session.calls[0] == "start"
        kind, buffer_ms, abort = session.calls[1]
        assert (kind, buffer_ms) == ("stop", 100)
        assert callable(abort) and abort() is False
    finally:
        dispatcher.close()


def test_a_late_idle_does_not_reset_a_machine_that_is_recording_again():
    """The window the start counter alone cannot close: the press lands after the worker set
    IDLE but before on_idle ran, so it has already bumped the counter by the time the callback
    reads it. A machine dropped out of HELD here would never stop on the release."""
    b, s, clock, d = auto_setup(dispatcher_cls=QueueingDispatcher)
    chord_down(b, clock, 0)
    for job in d.jobs:
        job()
    d.jobs.clear()
    assert b.machine.state == "HELD" and s.state == "RECORDING"
    b.session_idle()                        # the previous dictation's callback, arriving late
    for job in d.jobs:
        job()
    d.jobs.clear()
    assert b.machine.state == "HELD"        # still holding, still recording
    chord_up(b, clock, 400)
    clock.at_ms(460)
    b.tick()
    for job in d.jobs:
        job()
    assert s.calls == ["start", ("stop", 0)]  # and the release still stops it


# ---- Fn one-key: parsing, the Fn edge, the Fn-reading listener ---------------------------------


FN = hotkey.FN


def test_parse_chord_reads_fn_as_its_own_key():
    assert parse_chord("<fn>") == {FN}
    assert parse_chord("<Fn>") == {FN}        # pynput's parser is case-insensitive, so is ours
    assert canonical(FN) == FN                # canonical() keeps it as itself
    assert len({canonical(FN), FN}) == 1      # same hash, not just ==


def test_parse_chords_splits_alternatives():
    assert hotkey.parse_chords("<fn>|<alt_r>") == [frozenset({FN}), frozenset({KeyCode.from_vk(61)})]
    assert hotkey.parse_chords("<ctrl>+<shift>+<space>") == [frozenset(
        {canonical(Key.ctrl), canonical(Key.shift), canonical(Key.space)})]
    assert hotkey.parse_chords("<ctrl>+<space> | <fn>") == [
        frozenset({Key.ctrl, canonical(Key.space)}), frozenset({FN})]


@pytest.mark.parametrize("chord", ["<fn>|", "|<fn>", "<fn>||<alt_r>", "<nokey>"])
def test_a_malformed_chord_is_a_value_error(chord):
    with pytest.raises(ValueError):
        hotkey.parse_chords(chord)


def test_key_forms_keeps_one_side_of_a_modifier_reachable():
    """`<alt_r>` parses to KeyCode(vk=61) while canonical() folds Key.alt_r into Key.alt, so
    without the second form a right-Option chord could never fire."""
    alt_r = hotkey.parse_chords("<alt_r>")[0]
    assert alt_r <= hotkey.key_forms(Key.alt_r)
    assert not alt_r & hotkey.key_forms(Key.alt)        # left Option is not right Option
    assert Key.alt in hotkey.key_forms(Key.alt_r)       # but both still count as <alt>
    assert hotkey.key_forms(FN) == {FN}


def test_quartz_constants_match_quartz():
    Quartz = pytest.importorskip("Quartz")
    assert hotkey.KCG_EVENT_FLAGS_CHANGED == Quartz.kCGEventFlagsChanged
    assert hotkey.KCG_EVENT_FLAG_MASK_SECONDARY_FN == Quartz.kCGEventFlagMaskSecondaryFn


KEY_DOWN, KEY_UP, FLAGS_CHANGED = 10, 11, hotkey.KCG_EVENT_FLAGS_CHANGED
SECONDARY_FN = hotkey.KCG_EVENT_FLAG_MASK_SECONDARY_FN
LEFT_ARROW_VK = 123


def test_fn_edge_press_and_release():
    assert hotkey.fn_edge(FLAGS_CHANGED, 63, SECONDARY_FN | 0x100) == "press"
    assert hotkey.fn_edge(FLAGS_CHANGED, 63, 0x100) == "release"


def test_fn_edge_ignores_flags_changed_for_another_key():
    assert hotkey.fn_edge(FLAGS_CHANGED, 58, SECONDARY_FN) is None      # Option, with Fn held
    assert hotkey.fn_edge(FLAGS_CHANGED, 61, 0) is None


def test_fn_edge_never_reads_the_flag_off_an_arrow_key_down():
    """macOS sets SecondaryFn on every arrow and function key-down, with or without Fn."""
    assert hotkey.fn_edge(KEY_DOWN, LEFT_ARROW_VK, SECONDARY_FN) is None
    assert hotkey.fn_edge(KEY_UP, LEFT_ARROW_VK, SECONDARY_FN) is None
    assert hotkey.fn_edge(KEY_DOWN, 63, SECONDARY_FN) is None           # only flagsChanged counts


class FakeKeyboardListener(FakeQuartzListener):
    """pynput's darwin keyboard listener as FnReader sees it: callbacks plus `_handle_message`.
    The event is a (keycode, flags) pair, read back by an overridden `_fn_fields`."""

    def __init__(self, on_press=None, on_release=None):
        super().__init__()
        self.on_press, self.on_release = on_press, on_release


def fn_listener():
    edges = []
    cls = hotkey.listening(FakeKeyboardListener)
    lst = cls(on_press=lambda k, injected: edges.append(("press", k, injected)),
              on_release=lambda k, injected: edges.append(("release", k, injected)))
    lst._fn_fields = lambda event: event
    return lst, edges


def test_the_fn_reader_reports_fn_as_a_press_and_a_release():
    lst, edges = fn_listener()
    assert lst._handle_message("proxy", FLAGS_CHANGED, (63, SECONDARY_FN), None, False) is None
    assert lst._handle_message("proxy", FLAGS_CHANGED, (63, 0), None, False) is None
    assert edges == [("press", FN, False), ("release", FN, False)]
    assert lst.handled == []                  # pynput never saw them, so no stray release


def test_the_fn_reader_passes_every_other_event_to_pynput():
    lst, edges = fn_listener()
    lst._handle_message("proxy", FLAGS_CHANGED, (61, 0x80040), None, False)       # right Option
    lst._handle_message("proxy", KEY_DOWN, (LEFT_ARROW_VK, SECONDARY_FN), None, False)
    assert lst.handled == [FLAGS_CHANGED, KEY_DOWN]
    assert edges == []


def test_an_unreadable_event_falls_through_to_pynput_rather_than_raising():
    lst, edges = fn_listener()

    def boom(event):
        raise RuntimeError("not a CGEvent")

    lst._fn_fields = boom
    lst._handle_message("proxy", FLAGS_CHANGED, object(), None, False)
    assert lst.handled == [FLAGS_CHANGED] and edges == []


def test_the_fn_reader_still_recovers_a_disabled_tap(monkeypatch):
    enabled = []
    monkeypatch.setattr(hotkey, "enable_tap", enabled.append)
    lst, _ = fn_listener()
    tap = lst._create_event_tap()
    assert lst._handle_message("proxy", TAP_DISABLED_BY_TIMEOUT, "event", None, False) is None
    assert enabled == [tap]


def test_listening_composes_once_and_leaves_a_non_quartz_class_alone():
    cls = hotkey.listening(FakeKeyboardListener)
    assert issubclass(cls, hotkey.FnReader) and issubclass(cls, TapRecovery)
    assert hotkey.listening(FakeKeyboardListener) is cls

    class NoTap:
        pass

    assert hotkey.listening(NoTap) is NoTap


@pytest.mark.parametrize("mode", ["hold", "auto"])
def test_auto_and_hold_listeners_read_fn(mode):
    """Constructed, never started: pynput creates the tap in _run, not in __init__."""
    s = AutoSessionSpy()
    d = SessionDispatcher(s, start=False)
    listener = build_listener("<fn>|<alt_r>", mode, d, session=s, cfg=auto_cfg())
    assert isinstance(listener, hotkey.FnReader) and isinstance(listener, TapRecovery)
    assert isinstance(listener, keyboard.Listener)
    binding = getattr(listener, "auto_binding", None)
    if binding is not None:
        binding.close()


@pytest.mark.parametrize("chord", ["<fn>", "<fn>|<alt_r>", "<ctrl>+<fn>"])
def test_toggle_mode_refuses_fn(chord):
    d = SessionDispatcher(SessionSpy(), start=False)
    with pytest.raises(ValueError, match="toggle cannot see"):
        build_listener(chord, "toggle", d)


def test_toggle_mode_binds_each_alternative():
    s = SessionSpy()
    bindings = toggle_bindings("<ctrl>+<space>|<cmd>+d", s)
    assert set(bindings) == {"<ctrl>+<space>", "<cmd>+d", "<esc>"}


def test_chord_problem_and_chord_has_fn():
    assert hotkey.chord_has_fn("<fn>|<alt_r>") and hotkey.chord_has_fn("<FN>")
    assert not hotkey.chord_has_fn("<ctrl>+<shift>+<space>")
    assert hotkey.chord_problem("<fn>|<alt_r>", "auto") is None
    assert hotkey.chord_problem("<fn>|<alt_r>", "hold") is None
    assert "toggle cannot see" in hotkey.chord_problem("<fn>|<alt_r>", "toggle")
    assert "cannot be parsed" in hotkey.chord_problem("<nokey>", "auto")


@pytest.mark.parametrize("chord, words", [
    ("<fn>|<alt_r>", "Fn or right Option"),
    ("<ctrl>+<shift>+<space>", "Ctrl+Shift+Space"),
    ("<cmd>+d", "Cmd+D"),
    ("<fn>|<alt_r>|<f5>", "Fn, right Option or F5"),
])
def test_describe_chord_in_words(chord, words):
    assert hotkey.describe_chord(chord) == words


# ---- hold mode with Fn and alternatives --------------------------------------------------------


def test_hold_mode_starts_on_either_alternative():
    for down in (FN, Key.alt_r):
        spy = BufferSpy()
        tracker = hold_tracker("<fn>|<alt_r>", spy)
        tracker.press(down)
        tracker.release(down)
        assert spy.calls == ["start", ("stop", None)]


def test_hold_mode_ignores_left_option_for_a_right_option_chord():
    spy = BufferSpy()
    tracker = hold_tracker("<fn>|<alt_r>", spy)
    tracker.press(Key.alt)
    tracker.release(Key.alt)
    assert spy.calls == []


# ---- auto mode with Fn: alternatives and the combo guard ---------------------------------------


class FakeScheduler:
    """Stands in for the cue timer: keeps each callback until the test fires it. No thread."""

    def __init__(self):
        self.pending = []

    def __call__(self, seconds, fn):
        self.pending.append((seconds, fn))

    def fire(self):
        due, self.pending = self.pending, []
        for _, fn in due:
            fn()


def fn_setup(cfg=None, dispatcher_cls=InlineDispatcher, listener_factory=FakeAutoListener):
    session = AutoSessionSpy()
    dispatcher = dispatcher_cls(session)
    clock = FakeClock()
    binding = hotkey.auto_binding("<fn>|<alt_r>", session, dispatcher, cfg or auto_cfg(),
                                  clock=clock, listener_factory=listener_factory,
                                  tick_seconds=None, schedule=FakeScheduler())
    return binding, session, clock, dispatcher


def key_down(binding, clock, at_ms, key):
    clock.at_ms(at_ms)
    binding.on_press(key)


def key_up(binding, clock, at_ms, key):
    clock.at_ms(at_ms)
    binding.on_release(key)


@pytest.mark.parametrize("chord_key", [FN, Key.alt_r])
def test_either_alternative_holds_to_talk(chord_key):
    b, s, clock, _ = fn_setup()
    key_down(b, clock, 0, chord_key)
    assert s.calls == ["start"]
    key_up(b, clock, 400, chord_key)
    clock.at_ms(460)
    b.tick()
    assert s.calls == ["start", ("stop", 0)]


@pytest.mark.parametrize("chord_key", [FN, Key.alt_r])
def test_either_alternative_taps_to_lock(chord_key):
    b, s, clock, _ = fn_setup()
    key_down(b, clock, 0, chord_key)
    key_up(b, clock, 100, chord_key)
    assert b.machine.state == "LOCKED"
    key_down(b, clock, 3000, chord_key)
    assert s.calls == ["start", ("stop", 0)]


def test_left_option_does_not_trigger_a_right_option_chord():
    b, s, clock, _ = fn_setup()
    key_down(b, clock, 0, Key.alt)
    key_up(b, clock, 400, Key.alt)
    assert s.calls == []


def test_the_binding_passes_double_tap_ms_to_the_machine():
    b, s, clock, _ = fn_setup()
    assert b.machine.double_tap_ms == 500
    key_down(b, clock, 0, FN)
    key_up(b, clock, 80, FN)
    key_down(b, clock, 200, FN)               # the double-press: absorbed, still recording
    key_up(b, clock, 260, FN)
    assert s.calls == ["start"] and b.machine.state == "LOCKED"
    key_down(b, clock, 4000, FN)
    assert s.calls == ["start", ("stop", 0)]


def test_fn_hold_then_an_arrow_discards_quietly():
    """Fn+arrow is Home or End, not a dictation."""
    b, s, clock, _ = fn_setup()
    key_down(b, clock, 0, FN)
    key_down(b, clock, 150, Key.left)
    assert s.calls == ["start", "discard"]
    assert b.machine.state == "IDLE"
    key_up(b, clock, 200, Key.left)
    key_up(b, clock, 400, FN)
    clock.at_ms(500)
    b.tick()
    assert s.calls == ["start", "discard"]     # the release of a cancelled push stops nothing
    key_down(b, clock, 1000, FN)              # and the next press is a clean start
    assert s.calls == ["start", "discard", "start"]


def test_fn_hold_past_the_threshold_then_delete_still_discards():
    b, s, clock, _ = fn_setup()
    key_down(b, clock, 0, FN)
    b.machine.tick(400)                       # HOLDING, as a continuously ticking caller sees it
    assert b.machine.state == "HOLDING"
    key_down(b, clock, 450, Key.backspace)
    assert s.calls == ["start", "discard"] and b.machine.state == "IDLE"


def test_right_option_hold_then_a_letter_discards():
    """Option+e is the accent dead key, not a dictation."""
    b, s, clock, _ = fn_setup()
    key_down(b, clock, 0, Key.alt_r)
    key_down(b, clock, 100, KeyCode(char="´", vk=14))
    assert s.calls == ["start", "discard"]
    assert b.machine.state == "IDLE"


def test_other_keys_during_a_locked_recording_do_nothing():
    """The combo guard has to see this one: the second press of a double-press is held down,
    so the chord is active again, and the arrow lands under it. LOCKED must ignore it."""
    b, s, clock, _ = fn_setup()
    key_down(b, clock, 0, FN)
    key_up(b, clock, 100, FN)                 # tap: LOCKED, hands-free
    key_down(b, clock, 300, FN)               # the double-press, held: absorbed, still LOCKED
    key_down(b, clock, 400, Key.left)         # a combo key under the held chord
    assert s.calls == ["start"] and b.machine.state == "LOCKED"
    key_up(b, clock, 450, Key.left)
    key_up(b, clock, 500, FN)
    key_down(b, clock, 2000, KeyCode.from_char("a"))   # and plain typing, chord up
    assert s.calls == ["start"] and b.machine.state == "LOCKED"


def test_fn_pressed_to_stop_a_lock_then_an_arrow_changes_nothing():
    b, s, clock, _ = fn_setup()
    key_down(b, clock, 0, FN)
    key_up(b, clock, 100, FN)
    key_down(b, clock, 3000, FN)              # the stop
    key_down(b, clock, 3050, Key.left)        # combo under the stop press: machine is IDLE
    assert s.calls == ["start", ("stop", 0)]


def test_esc_under_a_held_fn_is_the_esc_it_always_was():
    b, s, clock, _ = fn_setup()
    key_down(b, clock, 0, FN)
    key_down(b, clock, 100, Key.esc)
    assert s.calls == ["start", "cancel"]     # one cancel, from Esc, not a second from the guard
    assert b.machine.state == "IDLE"


def test_the_chord_keys_own_repeat_is_not_a_combo():
    b, s, clock, _ = fn_setup()
    key_down(b, clock, 0, Key.alt_r)
    key_down(b, clock, 50, Key.alt_r)         # a repeated key-down of the chord itself
    assert s.calls == ["start"] and b.machine.state == "HELD"


def test_a_multi_key_chord_has_no_combo_guard():
    """Ctrl+Shift+Space users type nothing under the chord; the guard is for one-key chords."""
    b, s, clock, _ = auto_setup()
    chord_down(b, clock, 0)
    key_down(b, clock, 100, KeyCode.from_char("a"))
    assert s.calls == ["start"] and b.machine.state == "HELD"


def test_the_combo_guard_decides_on_the_dispatcher_not_the_listener_thread():
    b, s, clock, d = fn_setup(dispatcher_cls=QueueingDispatcher)
    key_down(b, clock, 0, FN)
    key_down(b, clock, 100, Key.left)
    assert s.calls == [] and b.machine.state == "IDLE"   # nothing touched on this thread
    assert len(d.jobs) == 2                              # press, combo: queued, in order
    for job in d.jobs:
        job()
    assert s.calls == ["start", "discard"] and b.machine.state == "IDLE"


def test_a_combo_during_processing_starts_nothing_later():
    """Fn+arrow while a dictation is still being transcribed: the Fn press is dropped as busy,
    the combo finds nothing to discard, and nothing starts once the dictation lands."""
    b, s, clock, _ = fn_setup()
    key_down(b, clock, 0, FN)
    key_up(b, clock, 400, FN)
    clock.at_ms(460)
    b.tick()
    assert s.state == "PROCESSING"
    key_down(b, clock, 800, FN)
    assert b.machine.state == "IDLE"
    key_down(b, clock, 850, Key.right)
    assert b.machine.state == "IDLE"
    key_up(b, clock, 900, Key.right)
    key_up(b, clock, 950, FN)
    s.finish()
    assert s.calls == ["start", ("stop", 0), "busy"]   # no start


# ---- silent combo, stop window, toggle sides, Fn parity ------------------------


def test_a_combo_key_silences_a_start_still_waiting_for_audio():
    """The start cue is played only once audio flows; a combo key landing before that skips it."""
    b, s, clock, d = fn_setup(dispatcher_cls=QueueingDispatcher)
    key_down(b, clock, 0, FN)
    d.jobs.pop(0)()                           # the press runs: START, with a quiet predicate
    quiet = s.quiet[0]
    assert quiet is not None and quiet() is False
    key_down(b, clock, 100, Key.left)         # counted here, on the listener thread
    assert quiet() is True                    # before the queued discard has even run


def test_a_multi_key_chord_start_is_never_silenced():
    b, s, clock, _ = auto_setup()
    chord_down(b, clock, 0)
    assert s.quiet == [None]


def test_a_double_press_that_stops_does_not_restart_after_processing():
    """The second press lands while the stopped take is PROCESSING. Remembered, it would replay
    as a brand-new recording once the dictation landed."""
    b, s, clock, _ = fn_setup()
    key_down(b, clock, 0, FN)
    key_up(b, clock, 80, FN)                  # tap: LOCKED
    key_down(b, clock, 3000, FN)              # the stop
    key_up(b, clock, 3060, FN)
    assert s.calls == ["start", ("stop", 0)] and s.state == "PROCESSING"
    key_down(b, clock, 3200, FN)              # the double-press's second half
    key_up(b, clock, 3260, FN)
    assert b.machine.state == "IDLE"
    clock.at_ms(5000)
    s.finish()
    assert s.calls == ["start", ("stop", 0)]  # no replayed start
    key_down(b, clock, 6000, FN)              # a later press is a clean start
    assert s.calls[-1] == "start"


@pytest.mark.parametrize("token", ["<alt_r>", "<alt_l>", "<ctrl_r>", "<shift_r>", "<cmd_r>",
                                   "<alt_gr>", "<Cmd_L>"])
def test_toggle_mode_refuses_one_side_of_a_modifier(token):
    problem = hotkey.chord_problem(f"{token}+d", "toggle")
    assert f"uses {token}" in problem and "cannot tell the sides apart" in problem
    assert 'set hotkey.chord = "<ctrl>+<shift>+<space>"' in problem
    assert hotkey.chord_problem(f"{token}+d", "auto") is None
    assert hotkey.chord_problem(f"{token}+d", "hold") is None
    d = SessionDispatcher(SessionSpy(), start=False)
    with pytest.raises(ValueError, match="cannot tell the sides apart"):
        build_listener(f"{token}+d", "toggle", d)


def test_toggle_mode_still_takes_side_less_modifiers():
    assert hotkey.chord_problem("<ctrl>+<alt>+<shift>+<cmd>+d", "toggle") is None


def test_the_fn_refusal_gives_the_exact_override():
    problem = hotkey.chord_problem("<fn>|<alt_r>", "toggle")
    assert 'set hotkey.chord = "<ctrl>+<shift>+<space>"' in problem


def test_fn_edge_reads_a_flag_set_event_while_fn_is_down_as_a_release():
    assert hotkey.fn_edge(FLAGS_CHANGED, 63, SECONDARY_FN, was_down=True) == "release"
    assert hotkey.fn_edge(FLAGS_CHANGED, 63, SECONDARY_FN, was_down=False) == "press"
    assert hotkey.fn_edge(FLAGS_CHANGED, 63, 0, was_down=True) == "release"
    assert hotkey.fn_edge(FLAGS_CHANGED, 63, 0, was_down=False) == "release"
    assert hotkey.fn_edge(KEY_DOWN, LEFT_ARROW_VK, SECONDARY_FN, was_down=True) is None


def test_the_fn_reader_alternates_edges_when_a_release_keeps_its_flag():
    lst, edges = fn_listener()
    lst._handle_message("proxy", FLAGS_CHANGED, (63, SECONDARY_FN), None, False)
    lst._handle_message("proxy", FLAGS_CHANGED, (63, SECONDARY_FN), None, False)  # stale flag
    lst._handle_message("proxy", FLAGS_CHANGED, (63, SECONDARY_FN), None, False)
    assert [e[0] for e in edges] == ["press", "release", "press"]


def test_quartz_names_are_resolved_once(monkeypatch):
    pytest.importorskip("Quartz")
    import Quartz

    monkeypatch.setattr(hotkey, "_QUARTZ_FIELDS", None)
    calls = []
    monkeypatch.setattr(Quartz, "CGEventGetIntegerValueField", lambda e, f: calls.append(f) or 63)
    monkeypatch.setattr(Quartz, "CGEventGetFlags", lambda e: 0)
    assert hotkey._fn_fields("event") == (63, 0)
    cached = hotkey._QUARTZ_FIELDS
    assert cached is not None
    assert hotkey._fn_fields("event") == (63, 0)
    assert hotkey._QUARTZ_FIELDS is cached


# ---- the quiet discard, against a real Session ---------------------------------------------------


def real_fn_binding(chord="<fn>|<alt_r>", cfg=None):
    from fakes import build as build_session

    session, parts = build_session()
    dispatcher = InlineDispatcher(session)
    clock = FakeClock()
    binding = hotkey.auto_binding(chord, session, dispatcher, cfg or auto_cfg(), clock=clock,
                                  listener_factory=FakeAutoListener, tick_seconds=None,
                                  schedule=FakeScheduler())
    return binding, session, parts, clock


@pytest.mark.parametrize("combo_key", [Key.left, Key.backspace, KeyCode.from_char("e")])
def test_a_combo_is_silent_on_a_real_session(combo_key):
    """No error cue, no "cancelled" line in history or on screen: Fn+Delete is a shortcut."""
    printed = []
    b, session, parts, clock = real_fn_binding()
    session.on_record = printed.append
    key_down(b, clock, 0, FN)
    assert session.state == "RECORDING"
    key_down(b, clock, 100, combo_key)
    assert session.state == "IDLE"
    assert "error" not in parts["sounds"].events
    assert parts["history"].records == [] and printed == []
    assert parts["injector"].texts == []
    key_up(b, clock, 150, combo_key)
    key_up(b, clock, 400, FN)
    clock.at_ms(500)
    b.tick()
    assert parts["history"].records == [] and parts["injector"].texts == []


def test_a_combo_before_the_first_frame_plays_no_start_cue_either():
    """With the session's start path given a predicate that already answers True (the combo
    key landed while it waited for audio), the start cue is skipped."""
    from fakes import build as build_session

    session, parts = build_session()
    session.start_recording(quiet_if=lambda: True)
    assert session.state == "RECORDING"
    session.discard()
    assert parts["sounds"].events == []
    assert parts["history"].records == []


def test_esc_on_a_real_session_still_cues_and_records_the_cancel():
    b, session, parts, clock = real_fn_binding()
    key_down(b, clock, 0, FN)
    key_down(b, clock, 100, Key.esc)
    assert parts["sounds"].events[-1] == "error"
    assert parts["history"].records[-1]["status"] == "cancelled"


# ---- the deferred start cue for one-key chords ----------------------------------------------


def test_a_combo_at_100_ms_plays_no_cue_at_all():
    b, session, parts, clock = real_fn_binding()
    key_down(b, clock, 0, FN)
    assert session.state == "RECORDING"       # the recording itself starts at once
    assert parts["sounds"].events == []       # but the cue waits for the window
    assert b._schedule.pending[0][0] == 0.150
    key_down(b, clock, 100, Key.left)         # Fn+arrow inside the window
    b._schedule.fire()                        # the window runs out
    assert parts["sounds"].events == []       # no start, no error: nothing at all
    assert parts["history"].records == []


def test_esc_inside_the_window_plays_no_start_cue():
    b, session, parts, clock = real_fn_binding()
    key_down(b, clock, 0, FN)
    key_down(b, clock, 100, Key.esc)
    b._schedule.fire()
    assert "start" not in parts["sounds"].events
    assert parts["history"].records[-1]["status"] == "cancelled"   # Esc still confirms


def test_a_plain_hold_plays_the_cue_once_after_the_window():
    b, session, parts, clock = real_fn_binding()
    key_down(b, clock, 0, FN)
    assert parts["sounds"].events == []
    b._schedule.fire()                        # 150 ms on: no combo, so the cue plays
    assert parts["sounds"].events == ["start"]
    b._schedule.fire()                        # nothing left to fire
    key_up(b, clock, 400, FN)
    clock.at_ms(460)
    b.tick()
    assert parts["sounds"].events.count("start") == 1


def test_a_tap_still_gets_its_cue_after_the_window():
    """Letting go is not a combo: a tap locks, and the locked recording is announced."""
    b, session, parts, clock = real_fn_binding()
    key_down(b, clock, 0, FN)
    key_up(b, clock, 80, FN)
    b._schedule.fire()
    assert parts["sounds"].events == ["start"]


def test_a_multi_key_chord_plays_the_cue_immediately():
    b, session, parts, clock = real_fn_binding(chord="<ctrl>+<space>")
    chord_down(b, clock, 0)
    assert parts["sounds"].events == ["start"]
    assert b._schedule.pending == []          # no timer for a chord that has no combo


def test_a_zero_window_cues_at_once_as_before():
    from dataclasses import replace

    cfg = auto_cfg()
    cfg = replace(cfg, hotkey=replace(cfg.hotkey, combo_window_ms=0))
    b, session, parts, clock = real_fn_binding(cfg=cfg)
    key_down(b, clock, 0, FN)
    assert parts["sounds"].events == ["start"]
    assert b._schedule.pending == []


def test_a_late_cue_for_an_earlier_recording_is_dropped():
    """The timer of a discarded take must not announce the next one."""
    b, session, parts, clock = real_fn_binding()
    key_down(b, clock, 0, FN)
    key_down(b, clock, 50, Key.left)          # discarded
    key_up(b, clock, 60, Key.left)
    key_up(b, clock, 70, FN)
    key_down(b, clock, 120, FN)               # a new start before the first timer fired
    first, second = b._schedule.pending
    first[1]()
    assert parts["sounds"].events == []
    second[1]()
    assert parts["sounds"].events == ["start"]


def test_the_cue_timer_only_queues_onto_the_dispatcher():
    b, s, clock, d = fn_setup(dispatcher_cls=QueueingDispatcher)
    key_down(b, clock, 0, FN)
    d.jobs.pop(0)()                           # the press: START, timer scheduled
    b._schedule.fire()
    assert "cue" not in s.calls and len(d.jobs) == 1   # queued, not run on the timer thread
    d.jobs.pop(0)()
    assert s.calls == ["start", "cue"]


# ---- each cue guard on its own ---------------------------------------------------


def test_no_cue_after_the_binding_is_closed():
    """Ctrl+C inside the window: the timer still fires, but shutdown announces nothing."""
    b, session, parts, clock = real_fn_binding()
    key_down(b, clock, 0, FN)
    b.close()
    b._schedule.fire()
    assert parts["sounds"].events == []


def test_a_combo_under_an_absorbed_double_press_keeps_the_locked_cue():
    """Tap, a held second press at 100 ms (absorbed, still LOCKED), an arrow at 120 ms. The
    arrow discards nothing in LOCKED, so the locked recording must still be announced."""
    b, session, parts, clock = real_fn_binding()
    key_down(b, clock, 0, FN)
    key_up(b, clock, 80, FN)                  # tap: LOCKED
    key_down(b, clock, 100, FN)               # the double-press, held
    key_down(b, clock, 120, Key.left)         # under the held chord, but LOCKED
    assert b.machine.state == "LOCKED" and session.state == "RECORDING"
    b._schedule.fire()
    assert parts["sounds"].events == ["start"]


def test_session_start_cue_plays_only_for_a_running_recording():
    from fakes import build as build_session

    session, parts = build_session()
    session.start_cue()                       # IDLE: nothing to announce
    assert parts["sounds"].events == []
    session.start_recording(defer_cue=True)
    assert session.state == "RECORDING" and parts["sounds"].events == []
    session.start_cue()
    assert parts["sounds"].events == ["start"]


def test_session_start_cue_honours_quiet_if():
    from fakes import build as build_session

    session, parts = build_session()
    session.start_recording(defer_cue=True)
    session.start_cue(quiet_if=lambda: True)
    assert parts["sounds"].events == []
    session.start_cue(quiet_if=lambda: False)
    assert parts["sounds"].events == ["start"]


def test_a_finished_recordings_late_timer_cannot_cue_the_next_one():
    """Threshold 50, window 40: A is a short hold that stops before its timer fires, then B
    starts. Firing both timers must give exactly one start cue, B's."""
    from dataclasses import replace

    cfg = auto_cfg()
    cfg = replace(cfg, hotkey=replace(cfg.hotkey, hold_threshold_ms=50, combo_window_ms=40))
    b, session, parts, clock = real_fn_binding(cfg=cfg)
    key_down(b, clock, 0, FN)                 # A starts, timer A pending
    key_up(b, clock, 60, FN)                  # past the 50 ms threshold: a hold
    clock.at_ms(120)
    b.tick()                                  # grace over: A stops and is processed inline
    assert session.state == "IDLE"
    key_down(b, clock, 200, FN)               # B starts, timer B pending
    assert session.state == "RECORDING"
    assert len(b._schedule.pending) == 2
    b._schedule.fire()                        # A's timer, then B's
    assert parts["sounds"].events.count("start") == 1


def test_a_cue_queued_ahead_of_the_combo_discard_stays_silent():
    """The timer queues the cue job, then the combo key lands. The cue runs first, while the
    machine is still HELD and the session still RECORDING, so only the combo counter taken on
    the listener thread can keep it quiet."""
    from fakes import build as build_session

    session, parts = build_session()
    dispatcher = QueueingDispatcher(session)
    clock = FakeClock()
    b = hotkey.auto_binding("<fn>|<alt_r>", session, dispatcher, auto_cfg(), clock=clock,
                            listener_factory=FakeAutoListener, tick_seconds=None,
                            schedule=FakeScheduler())

    def run_jobs():
        jobs, dispatcher.jobs = dispatcher.jobs, []
        for job in jobs:
            job()

    key_down(b, clock, 0, FN)
    run_jobs()                                # START: recording, cue deferred
    assert session.state == "RECORDING"
    b._schedule.fire()                        # the cue job is queued, not yet run
    assert len(dispatcher.jobs) == 1
    key_down(b, clock, 160, Key.left)         # the combo lands behind it
    run_jobs()
    assert "start" not in parts["sounds"].events
    assert session.state == "IDLE"


def test_the_auto_binding_hands_the_start_an_esc_check_taken_at_the_press():
    """Review S4: Esc can end the wait for the first block on any chord."""
    b, s, clock, _ = auto_setup()
    chord_down(b, clock, 0)
    abort = s.abort_ifs[0]
    assert abort is not None and abort() is False
    b.on_press(Key.esc)
    assert abort() is True


def test_the_hold_tracker_hands_the_start_an_esc_check():
    from sayso.hotkey import CancelWatch

    spy = BufferSpy()
    seen = []
    spy.start_recording = lambda abort_if=None: seen.append(abort_if)
    cancels = CancelWatch()
    tracker = hotkey.hold_tracker("<ctrl>+<space>", spy, post_release_ms=150, cancels=cancels)
    tracker.on_start()
    assert seen[0]() is False
    cancels.request()
    assert seen[0]() is True
