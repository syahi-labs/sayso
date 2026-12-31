"""One step of try_restart.py many times over, to find out why it failed once on macOS 27.

    uv run python scripts/try_restart.py /Applications/Sayso.app

For GitHub's Macs, by hand, after a change to src/sayso/app/restart.py or to how a recording ends.
Elsewhere it stops at once unless you add --on-this-mac, and then nobody else may use the Mac: like
packaging/first_run.py, which it borrows its hands and eyes from, it moves the pointer, presses keys
and lets Sayso listen for a moment. It needs clang, which comes with Apple's developer tools.

The microphone gets stuck on purpose. A small library, loaded into this Sayso alone, holds up the
call with which PortAudio ends a recording, for as long as a file is there. So it does not matter
whether PortAudio still has the fault that brings this about in real life.

Sayso lies in a folder with spaces and Hindi letters in its name. It has to say by itself that macOS
did not let go of the microphone, also on a recording bar that the pointer lies on, and take the
message back when the microphone comes back after all. A press beside an end that is only slow has
to record, and one after ten seconds has to be refused at once. Then Restart Sayso is clicked, once
in the menu and once on the recording bar. Each time the old Sayso has to end by itself, the same
app has to open again, never two at a time, and the settings, the history and a half-finished
download have to be as they were. Quit Sayso then has to end it for good.

Not covered: dictating after the restart. The Sayso that macOS opens has none of the permissions
that GitHub gives to the programs of its own machine, so it shows the setup guide.
"""
from __future__ import annotations

import ctypes
import json
import os
import signal
import subprocess
import sys
import tempfile
import time
import traceback
from pathlib import Path

import ApplicationServices as ax
import Quartz

from sayso.app import bar_model as bm
from sayso.app.errors import MIC_NO_SOUND, make_error, mic_stuck
from sayso.recorder import REFUSE_AFTER_S
from sayso.refine.smart_model import FILENAME

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "packaging"))
import first_run as fr

FOLDER = "My Apps मेरे ऐप"
STUCK = mic_stuck(False)   # such a machine has nothing to say, so no dictation of it is "safe"
NO_SOUND = make_error(MIC_NO_SOUND)
KEPT = (".config/sayso/config.toml", ".local/share/sayso/history.jsonl",
        f"Library/Application Support/Sayso/models/{FILENAME}.part")
# From the right end of the recording bar to a point on its button (bar_model.layout).
BAR_BUTTON = bm.PAD_R + bm.END_SPACER + bm.GAP + 20
MESSAGE_WIDTH = 350   # only the message makes the bar wider than this here
CLICK = Quartz.kCGEventLeftMouseDown, Quartz.kCGEventLeftMouseUp

# Its first act is to take itself out of the environment: the programs that Sayso starts, and the
# Sayso that opens after it, must not load it.
HOLD_UP = r"""
#include <AudioToolbox/AudioToolbox.h>
#include <dlfcn.h>
#include <fcntl.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

__attribute__((constructor)) static void once(void) { unsetenv("DYLD_INSERT_LIBRARIES"); }

static OSStatus stop(AudioUnit unit) {
    Dl_info caller;
    const char *hold = getenv("TRY_RESTART_HOLD"), *held = getenv("TRY_RESTART_HELD");
    if (dladdr(__builtin_return_address(0), &caller) && strstr(caller.dli_fname, "portaudio"))
        while (access(hold, F_OK) == 0) {
            close(open(held, O_CREAT | O_WRONLY, 0600));
            usleep(20000);
        }
    return AudioOutputUnitStop(unit);
}

__attribute__((used, section("__DATA,__interpose")))
static struct { const void *now, *before; } pair = {stop, AudioOutputUnitStop};
"""


def saysos() -> dict[int, str]:
    """Every Sayso that runs, with the path of its program. Not one that has ended and only waits
    for this program to ask for its exit code."""
    pids, path = (ctypes.c_int * 8192)(), ctypes.create_string_buffer(4096)
    found = {}
    for pid in pids[:libproc.proc_listallpids(pids, ctypes.sizeof(pids))]:
        if libproc.proc_pidpath(pid, path, len(path)) > 0 and path.value.endswith(b"/MacOS/Sayso"):
            found[pid] = os.fsdecode(path.value)
    return found


class Opened:
    """The Sayso that macOS opened. Unlike the first one it is no child of this program."""

    def __init__(self, pid: int) -> None:
        self.pid, self.returncode = pid, "unknown"

    def poll(self):
        return None if self.pid in saysos() else self.returncode

    def kill(self) -> None:
        os.kill(self.pid, signal.SIGKILL)


def start() -> None:
    """Sayso as a child of this program, so with its permissions."""
    hold.unlink(missing_ok=True)
    with open(fr.said, "ab") as out:
        fr.app = subprocess.Popen([str(program)], stdout=out, stderr=out, env={
            **os.environ, "HOME": str(fr.home), "DYLD_INSERT_LIBRARIES": str(library),
            "TRY_RESTART_HOLD": str(hold), "TRY_RESTART_HELD": str(held)})
    fr.sayso = ax.AXUIElementCreateApplication(fr.app.pid)


def menu_rows() -> list[str]:
    """Sayso's menu from top to bottom, read and closed again."""
    icon = (fr.get(fr.get(fr.sayso, "AXExtrasMenuBar"), "AXChildren") or [None])[0]
    if icon is None:
        return []
    ax.AXUIElementPerformAction(icon, "AXPress")
    time.sleep(0.6)
    rows = [fr.label(row) for row in fr.all_of(icon, "AXMenuItem")]
    fr.press(fr.ESCAPE)
    time.sleep(0.4)
    return [row for row in rows if row]


def bar() -> tuple[float, float, float, float]:
    """Where the recording bar is, from the top left of the screen. The menu bar's icon is at the
    top, and a window is higher."""
    for w in Quartz.CGWindowListCopyWindowInfo(Quartz.kCGWindowListOptionOnScreenOnly,
                                               Quartz.kCGNullWindowID):
        at = w[Quartz.kCGWindowBounds]
        if w[Quartz.kCGWindowOwnerPID] == fr.app.pid and at["Height"] < 80 and at["Y"] > 200:
            return at["X"], at["Y"], at["Width"], at["Height"]
    return 0.0, 0.0, 0.0, 0.0


def pointer(x: float, y: float, *kinds) -> None:
    for kind in (Quartz.kCGEventMouseMoved, *kinds):
        event = Quartz.CGEventCreateMouseEvent(None, kind, (x, y), Quartz.kCGMouseButtonLeft)
        Quartz.CGEventSetIntegerValueField(event, Quartz.kCGMouseEventClickState, 1)
        Quartz.CGEventPost(Quartz.kCGHIDEventTap, event)
        time.sleep(0.05)


def to_the_bar(*kinds) -> float:
    """The pointer goes to the middle of the recording bar. The answer is how wide the bar was."""
    x, y, width, height = bar()
    pointer(x + width / 2, y + height / 2, *kinds)
    return width


def click_its_button() -> None:
    """The one button of the recording bar: Done, or Restart Sayso."""
    x, y, width, height = bar()
    pointer(x + width - BAR_BUTTON, y + height / 2, *CLICK)


def take_a_picture() -> None:
    """For a person to look at. Not every machine allows one."""
    file = Path(os.environ.get("RUNNER_TEMP", work)) / "restart-sayso.png"
    subprocess.run(["/usr/sbin/screencapture", "-x", str(file)], check=False)
    fr.note(f"a picture of the screen: {file}")


def with_the_key() -> None:
    fr.press(fr.RIGHT_OPTION, 1.0)


def with_the_mouse() -> None:
    """A click on the recording bar begins, and Done ends. The pointer stays where Done was."""
    to_the_bar(*CLICK)
    time.sleep(1.5)
    click_its_button()


def hold_up_the_end(dictate) -> tuple[float, float]:
    """One recording whose end hangs from now on, and when it was over, on two clocks."""
    time.sleep(1)   # a recording before this one has ended by now
    held.unlink(missing_ok=True)
    hold.touch()
    dictate()
    over, clock = time.monotonic(), time.time()
    fr.wait_for("a recording whose end hangs (if not, this check is wrong, and not Sayso)",
                held.exists, 10)
    return over, clock


def wait_until_the_end_has_run(seconds: float) -> None:
    time.sleep(max(0.0, held.stat().st_birthtime + seconds - time.time()))


def refused() -> int:
    """How many presses Sayso has refused so far, from its history."""
    return (fr.home / KEPT[1]).read_text(encoding="utf-8").count('"mic_stuck"')


def get_stuck(dictate) -> None:
    """One recording whose end hangs. After it nobody touches a key or the mouse: the message has to
    come by itself. When it came is read off the recording bar, whose widths tell its lines apart.
    Opening the menu takes longer than a second."""
    (over, clock), widths = hold_up_the_end(dictate), [(0.0, 0)]
    while widths[-1][1] < MESSAGE_WIDTH and time.monotonic() < over + 20:
        width = round(bar()[2])
        time.sleep(0.05)
        if width == round(bar()[2]) != widths[-1][1]:   # else it is growing
            widths.append((time.monotonic() - over, width))
    x, y, width, height = bar()
    at = Quartz.CGEventGetLocation(Quartz.CGEventCreate(None))
    on_it = x <= at.x <= x + width and y <= at.y <= y + height
    fr.note(f"dictated {dictate.__name__.replace('_', ' ')}, the pointer lies "
            f"{'on the bar' if on_it else 'elsewhere'}. Seconds after the recording: its end began "
            f"at {held.stat().st_birthtime - clock:.2f}, and the bar was "
            + ", ".join(f"{points} points wide at {seconds:.2f}" for seconds, points in widths[1:]))
    if widths[-1][1] < MESSAGE_WIDTH:
        take_a_picture()
        fr.stop("the message on the recording bar did not come within 20 seconds")
    wanted = [STUCK.title, STUCK.more, STUCK.action_label]
    fr.wait_for("the message in the menu", lambda: menu_rows()[:3] == wanted, 20)
    fr.note(f"in the menu: {' | '.join(wanted)}")


def press_after_ten_seconds() -> None:
    """Refused at once: the key is still down then, and a press that waits would wait longer."""
    wait_until_the_end_has_run(REFUSE_AFTER_S + 0.5)
    before, pressed = refused(), time.time()
    fr.press(fr.RIGHT_OPTION, 2.0)
    fr.wait_for("the answer to a press after ten seconds", lambda: refused() > before, 3)
    took = (fr.home / KEPT[1]).stat().st_mtime - pressed
    if took > 1.5:
        fr.stop(f"a press after ten seconds was refused only after {took:.1f} s")
    fr.note(f"a press after ten seconds was refused after {took:.2f} s")


def press_beside_a_slow_end() -> None:
    """As with a headset that takes its time. The press waits as long as any other, and macOS lets
    go of the microphone meanwhile."""
    hold_up_the_end(with_the_key)
    wait_until_the_end_has_run(5)
    before = refused()
    fr.press(fr.RIGHT_OPTION, 0.12)   # a tap, so Sayso goes on listening
    time.sleep(1.5)
    hold.unlink()
    time.sleep(2.5)   # by now a press that waited in vain is over
    if "Listening" not in fr.status() or refused() > before:
        fr.stop("a press beside an end that was only slow did not record")
    fr.note("a press five seconds after a recording, whose end took more than six, recorded")


def click_in_the_menu() -> None:
    fr.wait_for("Restart Sayso in the menu", lambda: fr.menu(STUCK.action_label), 20)


def point_at_the_bar() -> None:
    """The message may have had its time by now. Pointing at the bar shows it again."""
    fr.wait_for("the message on the recording bar when the pointer comes to it",
                lambda: to_the_bar() > MESSAGE_WIDTH, 20)
    time.sleep(1)   # it has grown to its full width, and its button takes clicks by now
    take_a_picture()


def click_on_the_bar() -> None:
    point_at_the_bar()
    click_its_button()


def kept() -> dict[str, bytes]:
    return {name: (fr.home / name).read_bytes() for name in KEPT}


def restart(where: str, click) -> None:
    """Restart Sayso is clicked, and is left alone until nothing more can come of it."""
    old, before = fr.app, kept()
    click()
    clicked, ended, opened = time.monotonic(), None, None
    while opened is None or time.monotonic() - opened < 20:   # longer than its helper lives
        now = saysos()
        if len(now) > 1:
            fr.stop(f"more than one Sayso at a time: {now}")
        if ended is None and old.pid not in now:
            old.wait(5)   # now it is gone for its helper, too. An app of macOS's own is at once
            ended = time.monotonic()
        if ended is not None and opened is None and now:
            opened, [(pid, path)] = time.monotonic(), now.items()
        if opened is not None and pid not in now:
            fr.stop("the new Sayso ended by itself, or another one took its place")
        if opened is None and time.monotonic() - clicked > 45:
            fr.stop(f"Sayso did not {'end' if ended is None else 'open again'} in 45 seconds")
        time.sleep(0.1)
    look_at_macos_log()
    fr.app, fr.sayso = Opened(pid), ax.AXUIElementCreateApplication(pid)
    if old.returncode != 0:
        fr.stop(f"the old Sayso ended with exit code {old.returncode}")
    if Path(path) != program:
        fr.stop(f"another app opened: {path}")
    changed = [name for name, content in kept().items() if content != before[name]]
    if changed:
        fr.stop(f"not as they were: {changed}")
    if settings_of_this_mac.exists() != had_settings:
        fr.stop("the new Sayso has another home folder than the old one")
    fr.note(f"clicked {where}: Sayso ended after {ended - clicked:.1f} s, and the same app opened "
            f"after {opened - clicked:.1f} s, once")


def look_at_macos_log() -> None:
    if any(fr.WINDOW_ERROR.search(entry) for entry in fr.in_macos_log()):
        fr.stop("a function that macOS called went wrong, and macOS caught the error")


def quit_for_good() -> None:
    first = fr.wait_for("the new Sayso's menu", fr.menu, 60)
    fr.note(f"the new Sayso says: {first!r}")
    fr.wait_for("Quit Sayso in the menu", lambda: fr.menu("Quit Sayso"), 20)
    time.sleep(20)
    if saysos():
        fr.stop(f"a Sayso runs 20 seconds after Quit Sayso: {saysos()}")
    look_at_macos_log()
    fr.note("Quit Sayso ended it for good")


def records() -> list[dict]:
    """The history without its texts: what came of each press."""
    lines = (fr.home / KEPT[1]).read_text(encoding="utf-8").splitlines()
    return [{k: v for k, v in json.loads(line).items() if k in (
        "ts", "status", "code", "error", "audio_s", "latency_ms", "mode")} for line in lines]


def watch(seconds: float, since: float, widths: list) -> None:
    until = time.monotonic() + seconds
    while time.monotonic() < until:
        width = round(bar()[2])
        if not widths or widths[-1][1] != width:
            widths.append((round(time.monotonic() - since, 2), width))
        time.sleep(0.02)


def as_in_the_trial() -> None:
    """All that `try_restart.py` does before the step that failed once, in the same order."""
    pointer(200, 300)   # not on the recording bar
    get_stuck(with_the_key)
    point_at_the_bar()
    press_after_ten_seconds()
    hold.unlink()
    fr.wait_for("what came of that press", lambda: fr.status() == NO_SOUND.title, 20)
    had, since = len(records()), time.monotonic()
    fr.press(fr.RIGHT_OPTION, 0.12)
    held_down = time.monotonic() - since
    time.sleep(0.5)
    line = fr.status()
    if "Listening" not in line:
        fr.note(f"the tap before the step DID NOT RECORD | the key was down for {held_down:.3f} s "
                f"| menu: {line!r} | records since: {records()[had:]}")


def one(number: int) -> bool:
    """The step of `try_restart.py` that failed once: a tap five seconds after a recording whose
    end takes more than six. Here with all that there is to see of it."""
    as_in_the_trial()
    hold_up_the_end(with_the_key)
    wait_until_the_end_has_run(5)
    before, had, printed = refused(), len(records()), len(fr.what_sayso_printed())
    since = time.monotonic()
    fr.press(fr.RIGHT_OPTION, 0.12)
    held_down = time.monotonic() - since
    time.sleep(1.5)
    hold.unlink()
    time.sleep(2.5)
    line = fr.status()
    good = "Listening" in line and refused() == before
    time.sleep(1.5)
    fr.note(f"round {number}: {'recorded' if good else 'DID NOT RECORD'} | the key was down for "
            f"{held_down:.3f} s | menu: {line!r} | records since: {records()[had:]} | printed: "
            f"{fr.what_sayso_printed()[printed:]}")
    return good


def main() -> None:
    fr.wait_for("the Try it page, with Sayso listening", fr.through_the_guide, 400)
    (fr.home / KEPT[1]).parent.mkdir(parents=True, exist_ok=True)
    (fr.home / KEPT[1]).touch()
    results = []
    for number in range(1, int(os.environ.get("ROUNDS", "18")) + 1):
        results.append(one(number))
        if not results[-1] and results.count(False) == 1:
            take_a_picture()
    fr.note(f"over: {results.count(True)} of {len(results)} recorded")


if __name__ == "__main__":
    if os.environ.get("GITHUB_ACTIONS") != "true" and "--on-this-mac" not in sys.argv:
        sys.exit("This moves the pointer, presses keys and lets Sayso listen. It is meant for "
                 "GitHub's Macs. On one of your own, quit Sayso, add --on-this-mac and leave the "
                 "Mac alone until it ends.")
    libproc = ctypes.CDLL("/usr/lib/libproc.dylib")
    if saysos():
        sys.exit("A Sayso runs already. Quit it first.")
    settings_of_this_mac = Path.home() / ".config/sayso"
    reports = Path.home() / "Library/Logs/DiagnosticReports"
    had_settings, had_reports = settings_of_this_mac.exists(), set(reports.glob("Sayso*"))
    work = Path(tempfile.mkdtemp()).resolve()
    hold, held, library = work / "hold", work / "held", work / "hold_up.dylib"
    (work / "hold_up.c").write_text(HOLD_UP, encoding="utf-8")
    subprocess.run(["clang", "-dynamiclib", "-framework", "AudioToolbox", "-o", str(library),
                    str(work / "hold_up.c")], check=True)
    program = work / FOLDER / "Sayso.app/Contents/MacOS/Sayso"
    subprocess.run(["ditto", str(Path(sys.argv[1]).resolve()), str(program.parents[2])], check=True)
    fr.home, fr.said = work / "home", work / "said.txt"   # Sayso's home folder, new and empty
    fr.home.mkdir()
    start()
    if not ax.AXIsProcessTrusted():
        fr.stop("this program may not click and read windows here (Accessibility)")
    try:
        main()
    except Exception:  # noqa: BLE001 - what Sayso printed belongs beside it, and Sayso has to end
        traceback.print_exc()
        fr.stop("the check itself went wrong, see above")
