import threading

from sayso.dispatch import SessionDispatcher
from sayso.hotkey import hold_on_press, hold_tracker, toggle_bindings
from pynput.keyboard import Key


class SessionSpy:
    def __init__(self):
        self.calls = []

    def toggle(self, abort_if=None):
        self.calls.append("toggle" if abort_if is None else ("toggle", abort_if))

    def cancel(self):
        self.calls.append("cancel")

    def start_recording(self, abort_if=None):
        self.calls.append("start")

    def stop_recording(self, post_release_ms=None, should_abort=None):
        self.calls.append(("stop", post_release_ms, should_abort))


class RecordingDispatcher(SessionDispatcher):
    """A dispatcher with no worker: jobs are kept, never run, so a binding is observable."""

    def __init__(self, session):
        super().__init__(session, start=False)
        self.jobs = []

    def submit(self, fn):
        self.jobs.append(fn)


def test_every_wrapper_submits_the_matching_session_method():
    s = SessionSpy()
    d = RecordingDispatcher(s)
    d.toggle(); d.cancel(); d.start_recording(); d.stop_recording()
    assert d.jobs[:3] == [s.toggle, s.cancel, s.start_recording]
    assert s.calls == []  # nothing ran on the calling thread
    for job in d.jobs:
        job()
    assert s.calls == ["toggle", "cancel", "start", ("stop", None, None)]


def test_the_stop_wrapper_forwards_the_buffer_and_its_abort_predicate():
    """Hold mode calls this with both. A wrapper that dropped them would raise a TypeError on
    the listener thread, which stops the listener and ends dictation for the whole session."""
    s = SessionSpy()
    d = RecordingDispatcher(s)
    predicate = lambda: True  # noqa: E731 - identity is the point
    d.stop_recording(post_release_ms=250, should_abort=predicate)
    assert s.calls == []
    d.jobs[0]()
    assert s.calls == [("stop", 250, predicate)]


def test_toggle_bindings_submit_instead_of_calling_the_session():
    s = SessionSpy()
    d = RecordingDispatcher(s)
    bindings = toggle_bindings("<ctrl>+<space>", d)
    bindings["<ctrl>+<space>"]()
    bindings["<esc>"]()
    assert d.jobs == [s.toggle, s.cancel]
    assert s.calls == []


def test_hold_bindings_submit_instead_of_calling_the_session():
    s = SessionSpy()
    d = RecordingDispatcher(s)
    tracker = hold_tracker("<ctrl>+<space>", d)
    on_press = hold_on_press(tracker, d)
    on_press(Key.esc)
    on_press(Key.ctrl)
    on_press(Key.space)
    tracker.release(Key.space)
    assert d.jobs[:2] == [s.cancel, s.start_recording]
    assert s.calls == []
    for job in d.jobs:
        job()
    assert s.calls == ["cancel", "start", ("stop", None, None)]


def test_a_binding_returns_while_the_session_call_is_still_blocked():
    """The whole point: this call is the CGEventTap callback, and macOS kills a slow one."""
    gate, entered, done = threading.Event(), threading.Event(), threading.Event()

    class SlowSession:
        def toggle(self):
            entered.set()
            gate.wait(5)   # stands in for Pa_OpenStream under memory pressure
            done.set()

        def cancel(self):
            pass

    d = SessionDispatcher(SlowSession())
    try:
        bindings = toggle_bindings("<ctrl>+<space>", d)
        bindings["<ctrl>+<space>"]()
        assert entered.wait(5)      # the worker really did pick the job up
        assert not done.is_set()    # and the binding had returned long before it finished
        gate.set()
        assert done.wait(5)
    finally:
        gate.set()
        d.close()


def test_jobs_run_in_the_order_they_were_submitted():
    """A press then an Esc must execute press-then-Esc, or a cancel could beat its recording."""
    seen = []
    finished = threading.Event()
    d = SessionDispatcher(object())
    try:
        d.submit(lambda: seen.append("press"))
        d.submit(lambda: seen.append("esc"))
        d.submit(finished.set)
        assert finished.wait(5)
        assert seen == ["press", "esc"]
    finally:
        d.close()


def test_a_raising_job_does_not_take_the_worker_down():
    seen = []
    finished = threading.Event()
    d = SessionDispatcher(object())

    def boom():
        raise RuntimeError("PortAudio said no")

    try:
        d.submit(boom)
        d.submit(lambda: seen.append("next"))
        d.submit(finished.set)
        assert finished.wait(5)
        assert seen == ["next"]
    finally:
        d.close()


def test_close_stops_the_worker():
    d = SessionDispatcher(object())
    d.close()
    d._thread.join(5)
    assert not d._thread.is_alive()


def test_the_toggle_wrapper_forwards_its_esc_check():
    s = SessionSpy()
    d = RecordingDispatcher(s)
    predicate = lambda: False  # noqa: E731 - identity is the point
    d.toggle(abort_if=predicate)
    assert s.calls == []
    d.jobs[0]()
    assert s.calls == [("toggle", predicate)]
