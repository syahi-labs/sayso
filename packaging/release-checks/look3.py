"""Exploration, to be removed: why macOS's log holds no sandbox report of Sayso's real connections."""
import os
import re
import subprocess
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path

ROOT = Path.cwd()
WORK = Path(tempfile.mkdtemp()).resolve()
REPORTED = "(version 1)(allow default)(allow network-outbound (with report))"
TAGGED = '(version 1)(allow default)(allow network-outbound (with report) (with message "looked"))'
DENIED = "(version 1)(allow default)(deny network-outbound)"
SANDBOX = 'sender == "Sandbox"'


def env(home):
    return {"HOME": str(home), "TMPDIR": str(WORK), "PATH": "/usr/bin:/bin:/usr/sbin:/sbin", "LANG": "en_US.UTF-8"}


def show(since, *more):
    return subprocess.run(["/usr/bin/log", "show", "--style", "compact", "--start", f"{since:%Y-%m-%d %H:%M:%S}", *more],
                          capture_output=True, text=True, errors="replace").stdout.splitlines()


def count(lines, name):
    return sum(bool(re.search(rf"\b{name}\(\d+\)", line)) for line in lines)


def one(title, rule, command, seconds, home):
    print(f"\n=== {title}", flush=True)
    stream_file = WORK / f"stream-{time.time_ns()}.txt"
    with open(stream_file, "w") as out:
        stream = subprocess.Popen(["/usr/bin/log", "stream", "--style", "compact", "--predicate", SANDBOX],
                                  stdout=out, stderr=subprocess.STDOUT)
    time.sleep(3)
    began = datetime.now()
    program = subprocess.Popen(["sandbox-exec", "-p", rule, *map(str, command)], env=env(home), cwd=WORK,
                               stdout=subprocess.PIPE, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
    try:
        said = program.communicate(timeout=seconds)[0]
    except subprocess.TimeoutExpired:
        table = subprocess.run(["lsof", "-nP", "-i", "-a", "-p", str(program.pid)], capture_output=True, text=True).stdout
        print("open connections:", table.strip()[-400:])
        program.kill()
        said = program.communicate()[0]
    print("it said:", said.decode(errors="replace").strip()[-300:], "| exit", program.returncode, "| pid", program.pid)
    name = "curl" if "curl" in str(command[0]) else "Sayso"
    for wait in (1, 25):
        time.sleep(wait)
        lines = show(began, "--predicate", SANDBOX)
        print(f"log show after {wait} s more: {count(lines, name)} lines of {name} among {len(lines)}")
    for line in [line for line in lines if name in line][:12]:
        print("   ", line[:260])
    stream.terminate()
    stream.wait()
    live = stream_file.read_text(errors="replace").splitlines()
    print(f"log stream: {count(live, name)} lines of {name} among {len(live)}")
    for line in [line for line in live if name in line][:12]:
        print("   ", line[:260])
    every = show(began, "--info", "--debug")
    print(f"without a filter: {len(every)} lines")
    wanted = [line for line in every if str(program.pid) in line and ("andbox" in line or "network" in line)
              or "QUARANTINE" in line or re.search(r"\blost\b.*(message|log)", line)]
    for line in wanted[:25]:
        print("   *", line[:260])


def main():
    app = Path("/Applications/Sayso.app/Contents/MacOS/Sayso")
    clip = WORK / "clip.wav"
    subprocess.run(["say", "-o", str(clip), "--data-format=LEI16@16000", "Meera, the Kavya Labs report is ready."], check=True)
    once = [app, "once", "--file", clip, "--print"]
    curl = ["/usr/bin/curl", "-sS", "-o", "/dev/null", "-w", "%{http_code}", "https://models.syahi.sh/"]
    home = lambda name: Path(tempfile.mkdtemp(prefix=name, dir=WORK))
    one("curl, the paper's rule", REPORTED, curl, 30, home("a"))
    one("Sayso's download, the paper's rule", REPORTED, once, 25, home("b"))
    one("Sayso's download, a rule with a message", TAGGED, once, 25, home("c"))
    one("Sayso's download, denied", DENIED, once, 60, home("d"))
    one("curl again, the paper's rule", REPORTED, curl, 30, home("e"))
    print("\n=== hf_xet in the app")
    print(subprocess.run(["find", "/Applications/Sayso.app", "-iname", "*xet*"], capture_output=True, text=True).stdout or "nothing")
    print(subprocess.run(["codesign", "-dvv", str(app)], capture_output=True, text=True).stderr)


if __name__ == "__main__":
    sys.exit(main())
