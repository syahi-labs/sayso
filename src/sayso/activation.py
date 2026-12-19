"""The hold-or-toggle gesture, as a pure state machine. No threads, no clock, no session.

One chord, three behaviours, decided by how long it is held (hold-or-toggle). A tap starts a recording and leaves it running, hands-free; the next tap stops it. A hold
starts a recording on the way down and stops it on the way up. Esc cancels in both.

A double-press is a tap too. A press that lands in LOCKED within `double_tap_ms` of the press
that locked is absorbed, so a user's double-press locks the recording instead of
starting it and stopping it at once. The same window guards the other end: a press within
`double_tap_ms` of the press that stopped a locked recording is absorbed too, in IDLE and in
`pending_press`, so a double-press used to stop does not start the next recording. 0 turns
both off.

Everything here is a function of the timestamps it is handed: the caller owns the clock, the
threads and the session. `press`, `release`, `tick` and `session_idle` each return one `Effect`,
and the binding layer turns `START`/`STOP` into `Session.start_recording`/`stop_recording`. That
is what makes the gesture testable against a synthetic timeline with no pynput and no mic.

The caller must respect one rule, because the machine deliberately does not know about the
session: feed a chord-down to `press` while the session is IDLE or RECORDING, and to
`pending_press` while it is PROCESSING. A press dropped during PROCESSING would desync the
parity, and the next edge would start a recording that nobody ever stops; instead it is
remembered and replayed by `session_idle`.

States and every transition:

    state            press                      release                     tick
    IDLE             inside double_tap_ms of    none                        none
                     a LOCKED stop: none
                     (absorbed, stays IDLE);
                     otherwise START -> HELD
    HELD             none (auto-repeat)         < threshold: -> LOCKED      past threshold:
                                                >= threshold:                  -> HOLDING
                                                   -> RELEASE_PENDING
    LOCKED           inside double_tap_ms of    none (the tap's own key-up) none
                     the locking press: none
                     (absorbed, stays LOCKED);
                     otherwise STOP -> IDLE
    HOLDING          none (auto-repeat)         -> RELEASE_PENDING          none
    RELEASE_PENDING  -> HOLDING (a regrab        none (duplicate key-up)     grace elapsed:
                     inside the grace,                                         STOP -> IDLE
                     cancels the pending stop)
    PENDING_PRESS    none (chord down again)    none (remembers the key-up) none

`session_idle` says the session is not recording any more, whatever the machine believed.
In PENDING_PRESS it returns START and enters HELD if the chord is still down (the user is
mid-gesture, so the hold rule still applies from here) or LOCKED if it was already released
(the gesture was a tap, and a tap locks). In every other non-idle state the recording ended
without a gesture of ours: the duration cap, a dead microphone, a take with no audio in it.
The machine drops back to IDLE there, or the next tap would be read as the stop of a recording
that is already over and the user would press twice to start once. The caller must not report
a session that went idle before a recording it has since started; the binding guards that with
a start counter.

`pending_press` absorbs a press inside the stop window the same way `press` does in IDLE, and
stays IDLE: the stop it follows is what put the session into PROCESSING.

`reset` puts the machine back in IDLE and forgets a pending press and the stop window: Esc
cancels the recording, so the machine must not go on believing one is running.
"""
from __future__ import annotations

from enum import Enum

IDLE = "IDLE"
HELD = "HELD"
LOCKED = "LOCKED"
HOLDING = "HOLDING"
RELEASE_PENDING = "RELEASE_PENDING"
PENDING_PRESS = "PENDING_PRESS"

STATES = (IDLE, HELD, LOCKED, HOLDING, RELEASE_PENDING, PENDING_PRESS)

__all__ = ["HELD", "HOLDING", "IDLE", "LOCKED", "PENDING_PRESS", "RELEASE_PENDING", "STATES",
           "ActivationMachine", "Effect"]


class Effect(Enum):
    """What the caller must do to the session. Exactly one per call."""

    NONE = "none"
    START = "start"
    STOP = "stop"


class ActivationMachine:
    """Chord edges in, effects out. Times are milliseconds on the caller's own clock."""

    def __init__(self, threshold_ms: int, grace_ms: int, double_tap_ms: int = 0) -> None:
        self.threshold_ms = threshold_ms
        self.grace_ms = grace_ms
        self.double_tap_ms = double_tap_ms
        self.state = IDLE
        # When the current chord-down landed. Read in HELD (the threshold) and in LOCKED (the
        # double-press window, measured from the press that locked).
        self._press_ms: float = 0.0
        self._release_ms: float = 0.0   # when the deferred chord-up landed (RELEASE_PENDING only)
        self._stop_ms: float = float("-inf")  # when a press last stopped a LOCKED recording
        self._pending_released = False  # the remembered press was let go before the replay

    # ---- edges ------------------------------------------------------------------------------

    def press(self, t_ms: float) -> Effect:
        """A chord-down while the session is IDLE or RECORDING.

        A held chord arrives here repeatedly (macOS repeats the key-down), which is why every
        state that already has the chord down answers NONE."""
        if self.state == IDLE:
            if self._in_stop_window(t_ms):
                return Effect.NONE  # the second half of a double-press that stopped: not a start
            self._press_ms = t_ms
            self.state = HELD
            return Effect.START
        if self.state == LOCKED:
            if t_ms - self._press_ms < self.double_tap_ms:
                # The second half of a double-press, not a stop: the user meant "lock". Its
                # key-up arrives in LOCKED and is ignored there, like the first tap's.
                return Effect.NONE
            # The second tap of tap-to-lock. Its key-up arrives in IDLE and is ignored there.
            self.state = IDLE
            self._stop_ms = t_ms
            return Effect.STOP
        if self.state == RELEASE_PENDING:
            # The chord came back inside the grace, so the key-up was not the end of the
            # gesture: a bounced key, or a hand that shifted grip mid-sentence. Cancel the
            # stop. (Not macOS key auto-repeat: pynput on
            # darwin reports a held key as repeated key-downs with no key-up between them, so
            # a repeat never reaches this state in the first place.)
            self.state = HOLDING
            return Effect.NONE
        if self.state == PENDING_PRESS:
            self._pending_released = False  # down again: replay it as a hold, not as a tap
        return Effect.NONE  # HELD and HOLDING: the chord is already down

    def release(self, t_ms: float) -> Effect:
        """A chord-up. Never stops anything by itself; the stop rides on the next `tick`."""
        if self.state == HELD:
            if t_ms - self._press_ms < self.threshold_ms:
                self.state = LOCKED  # a tap: the recording stays running, hands-free
                return Effect.NONE
            self._release_ms = t_ms
            self.state = RELEASE_PENDING
            return Effect.NONE
        if self.state == HOLDING:
            self._release_ms = t_ms
            self.state = RELEASE_PENDING
            return Effect.NONE
        if self.state == PENDING_PRESS:
            self._pending_released = True
        return Effect.NONE  # IDLE, LOCKED, RELEASE_PENDING

    def tick(self, t_ms: float) -> Effect:
        """The only call that can produce the push-to-talk stop, once the grace has run out."""
        if self.state == RELEASE_PENDING:
            if t_ms - self._release_ms >= self.grace_ms:
                self.state = IDLE
                return Effect.STOP
            return Effect.NONE
        if self.state == HELD and t_ms - self._press_ms >= self.threshold_ms:
            # Not required by the binding (which only ticks during the grace) but it keeps the
            # machine honest for any caller that ticks continuously: past the threshold the
            # gesture is a hold, whether or not the key-up has arrived yet.
            self.state = HOLDING
        return Effect.NONE

    # ---- the session talking back ------------------------------------------------------------

    def pending_press(self, t_ms: float) -> Effect:
        """A chord-down that arrived while the session was PROCESSING. Remembered, not dropped,
        unless it is the second half of a double-press that stopped a locked recording."""
        if self.state == IDLE and self._in_stop_window(t_ms):
            return Effect.NONE
        self.state = PENDING_PRESS
        self._press_ms = t_ms
        self._pending_released = False
        return Effect.NONE

    def session_idle(self, t_ms: float) -> Effect:
        """The session is idle. Replays a remembered press; otherwise nothing is recording."""
        if self.state != PENDING_PRESS:
            # HELD, HOLDING, LOCKED or RELEASE_PENDING here all mean the recording this machine
            # thought it owned ended without us: the cap, a dead mic, an empty take. Believing
            # otherwise costs the user the next press.
            self.state = IDLE
            return Effect.NONE
        if self._pending_released:
            self.state = LOCKED  # the gesture was a tap; a tap locks, and the next press stops
        else:
            self._press_ms = t_ms  # still held: measure the threshold from the replay
            self.state = HELD
        self._pending_released = False
        return Effect.START

    def reset(self) -> None:
        """Esc. The recording is gone, so no pending stop and no pending press may survive it."""
        self.state = IDLE
        self._press_ms = self._release_ms = 0.0
        self._stop_ms = float("-inf")
        self._pending_released = False

    def _in_stop_window(self, t_ms: float) -> bool:
        return t_ms - self._stop_ms < self.double_tap_ms
