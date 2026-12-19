"""Small helpers shared by test modules (`tests` is on pythonpath, see pyproject.toml)."""
import time


def wait_until(predicate, timeout=10.0):
    """Poll until `predicate()` is true; a generous ceiling instead of a fixed sleep, so a
    slow, loaded CI runner cannot starve a background thread into a spurious failure while a
    fast machine still finishes in milliseconds.

    The timeout must stay BELOW any blocking timeout inside the fake under test (a
    `release.wait(5)` and the like): otherwise the fake unblocks on its own before this gives
    up, and a test that exists to prove "X never blocks on Y" passes against code that does."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.005)
    return bool(predicate())
