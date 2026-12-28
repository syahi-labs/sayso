"""A trial for GitHub's Macs: what the sandbox's reports, macOS's log and a packet capture say about
the connections of a program, and how Sayso behaves there. It only looks and never fails."""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile
import time
import traceback
from pathlib import Path

ROOT = Path.cwd()
APP, OFFLINE = ROOT / "dist/Sayso.app", ROOT / "dist/offline/Sayso.app"
BIN = "Contents/MacOS/Sayso"
REPORT = "(version 1)(allow default)(allow network-outbound (with report))"
TAGGED = '(version 1)(allow default)(allow network-outbound (with report) (with message "sayso-look"))'
DENY = "(version 1)(allow default)(deny network-outbound)"
HOST = "models.syahi.sh"
WORK = Path(tempfile.mkdtemp())
T0 = time.monotonic()


def title(text):
    print(f"::endgroup::\n::group::{time.monotonic() - T0:6.1f} s  {text}", flush=True)


def run(*command, seconds=200, show=4000, **more):
    began = time.monotonic()
    print("$", " ".join(map(str, command))[:700], flush=True)
    try:
        done = subprocess.run([str(c) for c in command], capture_output=True, text=True, timeout=seconds, **more)
    except subprocess.TimeoutExpired as late:
        print(f"   still running after {seconds} s; it had printed {str(late.stdout)[-600:]!r}", flush=True)
        return None
    print(done.stdout[-show:], done.stderr[-show:], sep="\n--- stderr\n" if done.stderr else "")
    print(f"   exit {done.returncode} after {time.monotonic() - began:.1f} s", flush=True)
    return done


def bare(home):
    """As a person's Mac: none of the variables that tell a library it runs on a test machine."""
    return {"PATH": "/usr/bin:/bin:/usr/sbin:/sbin", "HOME": str(home), "TMPDIR": tempfile.gettempdir(),
            "LANG": "en_US.UTF-8"}


def home(name):
    folder = WORK / name
    folder.mkdir()
    return folder


def reports(minutes=3, *more):
    return run("/usr/bin/log", "show", "--last", f"{minutes}m", "--style", "compact", *more, "--predicate",
               'sender == "Sandbox" AND eventMessage CONTAINS "network-outbound"', show=9000)


class Capture:
    """Packets with the name of the program that they belong to."""

    def __init__(self, name):
        self.file = WORK / f"{name}.pcapng"

    def __enter__(self):
        self.program = subprocess.Popen(["sudo", "-n", "/usr/sbin/tcpdump", "-i", "pktap,all", "-s", "1600", "-w", str(self.file)],
                                        stderr=subprocess.PIPE, text=True)
        time.sleep(3)
        return self

    def __exit__(self, *_):
        time.sleep(2)
        subprocess.run(["sudo", "-n", "pkill", "-INT", "tcpdump"], check=False)
        print("tcpdump said:", self.program.communicate(timeout=30)[1][-600:], flush=True)
        subprocess.run(["sudo", "-n", "chmod", "644", str(self.file)], check=False)
        print("size of the capture:", self.file.stat().st_size if self.file.exists() else None, flush=True)

    def show(self, about, *more, lines=60):
        done = subprocess.run(["/usr/sbin/tcpdump", "-r", str(self.file), "-n", "-k", "NPD", "-Q", about, *more],
                              capture_output=True, text=True)
        found = done.stdout.splitlines()
        print(f"--- {about} {' '.join(more)}: {len(found)} lines, exit {done.returncode} {done.stderr[-300:]}")
        print("\n".join(line[:260] for line in found[:lines]), flush=True)


def machine():
    title("the machine")
    for command in (["sw_vers"], ["csrutil", "status"], ["sysctl", "hw.memsize", "hw.ncpu", "machdep.cpu.brand_string"],
                    ["id"], ["df", "-h", "/"], ["/usr/sbin/tcpdump", "--version"], ["scutil", "--dns"], ["ifconfig", "-l"]):
        run(*command, show=1500)
    voices = subprocess.run(["say", "-v", "?"], capture_output=True, text=True).stdout.splitlines()
    print(len(voices), "voices;", "\n".join(v for v in voices if "en_US" in v or "en_IN" in v or "hi_IN" in v))
    print("variables that a library may read:", sorted(k for k in os.environ if k in ("CI", "GITHUB_ACTIONS", "TF_BUILD")))


def programs():
    title("the sandbox's reports about curl")
    address = f"https://{HOST}/"
    with Capture("curl") as capture:
        run("sandbox-exec", "-p", REPORT, "/usr/bin/curl", "-sI", address, show=300)
        run("sandbox-exec", "-p", TAGGED, "/usr/bin/curl", "-sI", address, show=300)
        run("sandbox-exec", "-p", DENY, "/usr/bin/curl", "-sSI", address, show=300)
        run("sandbox-exec", "-p", REPORT, "/usr/bin/curl", "-sI", "https://1.1.1.1/", show=300)
        for wait in (0, 1, 2, 4, 8):
            time.sleep(wait)
            done = subprocess.run(["/usr/bin/log", "show", "--last", "2m", "--style", "compact", "--predicate",
                                   'sender == "Sandbox" AND eventMessage CONTAINS "curl"'], capture_output=True, text=True)
            print(f"after {wait} more seconds: {sum('network-outbound' in line for line in done.stdout.splitlines())} lines", flush=True)
    reports()
    reports(3, "--info", "--debug")
    run("/usr/bin/log", "show", "--last", "3m", "--style", "ndjson", "--predicate",
        'sender == "Sandbox" AND eventMessage CONTAINS "curl"', show=3000)
    title("the packets of curl")
    capture.show("proc = curl or eproc = curl")
    capture.show("proc = curl or eproc = curl", "udp port 53")
    capture.show("proc = mDNSResponder", "port 53", lines=30)


def clips():
    title("the clips")
    short = "The Kavya Labs report is ready. Please send it to Meera before lunch tomorrow."
    hindi = "कल सुबह ग्यारह बजे मीटिंग है। रिपोर्ट आज शाम तक भेज दीजिए।"
    long = " ".join([
        "Good morning, everybody.", "The new office opens on the first Monday of March.",
        "Every room has a large window and a small balcony.", "The kitchen is on the second floor, next to the stairs.",
        "Please bring your own cup, because the old ones are still in boxes.",
        "Meera will explain the new doors, and Kabir will explain the lights.",
        "The garden needs water twice a week, and more in the summer.",
        "On Tuesday the painters come back for the blue wall.", "Nobody should park a bicycle in front of the gate.",
        "The library has two hundred books, and most of them are about bridges.",
        "If the lift stops, press the yellow button and wait for a voice.",
        "The coffee machine takes four minutes in the morning.",
        "Our neighbours make wooden toys, and they are happy to show them.",
        "The train to the city leaves every twenty minutes until midnight.",
        "On Friday we eat together, and somebody will play the violin.",
        "Thank you for your patience, and see you in the garden."])
    for name, voice, text in (("short", "Samantha", short), ("hindi", "Lekha", hindi), ("long", "Samantha", long),
                              ("longer", "Samantha", " ".join([long] * 4))):
        run("say", "-v", voice, "-o", WORK / f"{name}.wav", "--data-format=LEI16@16000", text)
        run("afinfo", "-b", WORK / f"{name}.wav")


def once(app, where, clip, profile, *more, seconds=500):
    return run("sandbox-exec", "-p", profile, app / BIN, "once", "--file", WORK / f"{clip}.wav", "--print", *more,
               seconds=seconds, env=bare(where))


def offline():
    title("the offline app without the network")
    where = home("offline")
    for clip in ("short", "hindi", "long", "longer"):
        once(OFFLINE, where, clip, DENY)
    run("find", where, "-type", "f", "-exec", "stat", "-f", "%Sp %Lp %z %N", "{}", ";")
    run("wc", "-l", where / ".local/share/sayso/history.jsonl")
    title("the normal app without the network and without its model")
    once(APP, home("empty"), "short", DENY)


def local():
    title("the long clip with reports")
    where = home("local")
    with Capture("local") as capture:
        once(OFFLINE, where, "long", TAGGED)
        once(OFFLINE, where, "longer", TAGGED)
    reports(6)
    capture.show("proc = Sayso or eproc = Sayso")
    run("find", where / "Library", "-maxdepth", "3")


def usage_data_on():
    title("a copy of the app in which onnxruntime's usage data is on")
    copy = WORK / "on/Sayso.app"
    copy.parent.mkdir()
    run("cp", "-cR", OFFLINE, copy)
    for path in copy.rglob("*"):
        if path.is_file() and not path.is_symlink() and path.stat().st_size < 200_000_000:
            data = path.read_bytes()
            if b"ORT_DISABLE_TELEMETRY" in data:
                print("holds the name:", path.relative_to(copy), data.count(b"ORT_DISABLE_TELEMETRY"), data[:4], flush=True)
                if data[:4] == b"\xcf\xfa\xed\xfe":
                    path.write_bytes(data.replace(b"ORT_DISABLE_TELEMETRY", b"ORT_DISABLE_TELEMETRX"))
                    run("codesign", "--force", "--sign", "-", path)
    where = home("on")
    with Capture("on") as capture:
        once(copy, where, "longer", TAGGED)
    reports(4)
    capture.show("proc = Sayso or eproc = Sayso")
    capture.show("proc = Sayso or eproc = Sayso", "udp port 53")
    run("find", where / "Library", "-maxdepth", "5")
    run("sandbox-exec", "-p", DENY, copy / BIN, "selftest", "--expect-stub", env=bare(home("on-selftest")))


def first_download():
    title("the normal app in an empty home folder")
    where = home("first")
    with Capture("first") as capture:
        once(APP, where, "short", TAGGED)
    reports(3)
    capture.show("proc = Sayso or eproc = Sayso", lines=25)
    capture.show("proc = Sayso or eproc = Sayso", "udp port 53")
    capture.show("proc = Sayso or eproc = Sayso", "tcp[tcpflags] & tcp-syn != 0")
    print("names in the packets:", names(capture.file))
    title("the same app, its model there, without the network")
    once(APP, where, "short", DENY)
    title("a model from another host")
    where = home("other")
    with Capture("other") as capture:
        once(APP, where, "short", TAGGED, "--set", "stt.backend=whisper", "--set", "stt.whisper_model=tiny")
    reports(3)
    capture.show("proc = Sayso or eproc = Sayso", "udp port 53")
    capture.show("proc = Sayso or eproc = Sayso", "tcp[tcpflags] & tcp-syn != 0")
    print("names in the packets:", names(capture.file))


def names(file):
    found = re.findall(rb"(?<![\w.-])(?:[a-z0-9-]{1,40}\.)+(?:com|co|sh|net|org|io|dev|ai|microsoft)(?![\w.-])", file.read_bytes())
    count = {}
    for name in found:
        count[name.decode()] = count.get(name.decode(), 0) + 1
    return count


def first_run():
    title("the first run with the setup guide, with reports")
    tools = WORK / "tools"
    tools.mkdir()
    shutil.copy(ROOT / "packaging/first_run.py", tools)
    plain = (ROOT / "packaging/plain_mac.sb").read_text("utf-8")
    (tools / "plain_mac.sb").write_text(plain + '(allow network-outbound (with report) (with message "sayso-look"))\n', "utf-8")
    homes = WORK / "homes"
    homes.mkdir()
    shutil.rmtree("/Applications/Sayso.app", ignore_errors=True)
    run("ditto", APP, "/Applications/Sayso.app")
    with Capture("guide") as capture:
        run(ROOT / ".venv/bin/python", tools / "first_run.py", "/Applications/Sayso.app", "--on-this-mac",
            seconds=600, show=9000, env={**bare(Path.home()), "TMPDIR": str(homes)})
    reports(8)
    capture.show("proc = Sayso or eproc = Sayso", "udp port 53")
    capture.show("proc = Sayso or eproc = Sayso", "tcp[tcpflags] & tcp-syn != 0")
    run("find", homes, "-maxdepth", "6", "-type", "f", "-exec", "stat", "-f", "%Lp %z %N", "{}", ";")


for part in (machine, programs, clips, offline, local, first_download, usage_data_on, first_run):
    try:
        part()
    except Exception:  # noqa: BLE001 - the next part may still show something
        traceback.print_exc()
title("the end")
print("::endgroup::")
