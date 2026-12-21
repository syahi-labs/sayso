"""One worker thread between the hotkey listener and the session.

macOS kills an event tap whose callback takes too long: the tap is disabled with
`kCGEventTapDisabledByTimeout` and pynput never re-arms it, so the hotkey goes dead after
the press that was slow. `Session.start_recording` opens a PortAudio stream, which under
memory pressure can block for seconds, and it used to do that on pynput's listener thread.

So nothing the hotkey layer calls may be slow. Every binding calls `submit`, which returns
as soon as the job is on the queue; one dedicated daemon thread runs the jobs in the order
they arrived, so a press followed by an Esc still executes press-then-Esc.

`Session`'s own API is unchanged: `once` and the tests keep calling it synchronously."""
from __future__ import annotations

import queue
import threading
from typing import Callable

_STOP = object()


class SessionDispatcher:
    """Hotkey-facing wrappers around a session. Each one submits and returns immediately."""

    def __init__(self, session, name: str = "sayso-hotkey", start: bool = True) -> None:
        self.session = session
        self._queue: queue.SimpleQueue = queue.SimpleQueue()
        self._thread = threading.Thread(target=self._run, name=name, daemon=True)
        self._started = False
        if start:
            self.start()

    def start(self) -> None:
        if not self._started:
            self._started = True
            self._thread.start()

    def submit(self, fn: Callable[[], None]) -> None:
        """Queue one job. Never blocks: SimpleQueue.put on an unbounded queue cannot wait."""
        self._queue.put(fn)

    def close(self) -> None:
        """Ask the worker to finish. Queued jobs still run; the thread is a daemon anyway."""
        self._queue.put(_STOP)

    # ---- the four calls the hotkey layer makes -----------------------------------------------

    def toggle(self, abort_if: Callable[[], bool] | None = None) -> None:
        """`abort_if` is forwarded like start_recording's; left out, the plain call."""
        if abort_if is None:
            self.submit(self.session.toggle)
        else:
            self.submit(lambda: self.session.toggle(abort_if=abort_if))

    def cancel(self) -> None:
        self.submit(self.session.cancel)

    def start_recording(self, abort_if: Callable[[], bool] | None = None) -> None:
        """`abort_if` is forwarded so Esc can end the wait for the first block (see
        Session.start_recording); left out, the call is the plain one it always was."""
        if abort_if is None:
            self.submit(self.session.start_recording)
        else:
            self.submit(lambda: self.session.start_recording(abort_if=abort_if))

    def stop_recording(self, post_release_ms: float | None = None,
                       should_abort: Callable[[], bool] | None = None) -> None:
        """Both arguments are forwarded: the hold binding passes a post-release buffer and the
        predicate that lets Esc out of it, and a wrapper that quietly dropped them would raise
        a TypeError on pynput's listener thread, which stops the listener and ends dictation
        for the session. Always a lambda, so the signature can never drift from the Session's
        again without a test noticing."""
        self.submit(lambda: self.session.stop_recording(post_release_ms, should_abort))

    # ---- the worker --------------------------------------------------------------------------

    def _run(self) -> None:
        while True:
            job = self._queue.get()
            if job is _STOP:
                return
            try:
                job()
            except Exception:  # noqa: BLE001 - belt and braces: Session guards itself, but a
                # worker that died would take every later press with it, silently.
                pass
