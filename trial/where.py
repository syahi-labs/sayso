"""A trial, not for main: where in a recording sound is missing, in its middle or at its end, and what macOS says about it."""
import datetime
import math
import subprocess
import time

WALL = time.time() - time.monotonic()


def jumps(seen, least=0.02):
    """Sound left out in the middle: [[seconds after the first sound, ms left out]]. `seen` holds (moment, samples so far, 16,000 a second).
    A moment less the sound so far is the start of the recording, at the earliest. Sound left out makes every later one later."""
    if len(seen) < 7:
        return []
    e = [t - n / 16000 for t, n in seen]
    cuts = []

    def look(a, b):
        if b - a < 7:
            return
        early, late = [math.inf] * (b + 1), [math.inf] * (b + 1)
        for i in range(a, b):
            early[i + 1] = min(early[i], e[i])
        for i in range(b - 1, a - 1, -1):
            late[i] = min(late[i + 1], e[i])
        found = [(late[i] - early[i], i) for i in range(a + 3, b - 2)]     # every place behind a gap shows it too: the first one is the gap
        best = max(d for d, _ in found)
        if best > least:
            at = next(i for d, i in found if d >= best - 0.012)
            cuts.append(at)
            look(a, at)
            look(at, b)

    look(0, len(e))
    edges = [0, *sorted(cuts), len(e)]
    lows = [min(e[a:b]) for a, b in zip(edges, edges[1:])]
    return [[round(seen[at][0] - seen[0][0], 2), round(1000 * (y - x))] for at, x, y in zip(edges[1:], lows, lows[1:])]


def wall(t):
    return datetime.datetime.fromtimestamp(t + WALL).strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]


def near(said, moment, within=0.25):
    """The lines of macos_said() close to a moment, with the distance in ms."""
    day = lambda x: int(x[:2]) * 3600 + int(x[3:5]) * 60 + float(x[6:12])  # noqa: E731
    at = day(wall(moment)[11:23])
    return [[round(1000 * (day(line) - at)), line[13:]] for line in said if line[2:3] == ":" and abs(day(line) - at) <= within]


def macos_said(since, until):
    """What macOS wrote about late sound threads between two moments: [time of day, first words]."""
    try:
        text = subprocess.run(["/usr/bin/log", "show", "--start", wall(since)[:19], "--end", wall(until + 1)[:19], "--style", "compact", "--info",
                               "--predicate", 'process != "log" AND eventMessage CONTAINS[c] "skipping cycle"'],
                              capture_output=True, text=True, timeout=60, check=False).stdout
    except subprocess.TimeoutExpired:
        return ["log show took too long"]
    return [line[11:23] + " " + line[line.find("]") + 1:].strip()[:110] for line in text.splitlines() if line[:2] == "20"]


if __name__ == "__main__":      # try the calculation on made-up recordings: nothing left out, one step in the middle, two, one at the end
    import random

    def made(gone, late=0.0, n=16, seed=1):
        r, t, s, got = random.Random(seed), 100.0, 0.0433, []
        k = 0
        for i in range(n):
            t += s * (1 + gone.get(i, 0))
            k += round(s * 16000)
            got.append((t + r.random() * late, k))
        return got

    for name, x in (("whole", {}), ("one in the middle", {8: 1}), ("two at once", {8: 2}), ("two apart", {5: 1, 11: 1}), ("the last one", {15: 1})):
        print(name, "on time", jumps(made(x)), "| late by up to 30 ms", [jumps(made(x, 0.03, seed=k)) for k in range(3)])
    long = made({60: 1, 150: 2}, 0.03, 200)
    print("long", jumps(long))
