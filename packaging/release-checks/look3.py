"""Exploration, to be removed: whose connections do the sandbox's reports show on GitHub's Macs?"""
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
DENIED = "(version 1)(allow default)(deny network-outbound)"
SANDBOX = 'sender == "Sandbox"'
ASK = "import socket; socket.create_connection(('models.syahi.sh', 443), 10); print('connected')"


def one(title, rule, *command):
    home = tempfile.mkdtemp(dir=WORK)
    env = {"HOME": home, "TMPDIR": str(WORK), "PATH": "/usr/bin:/bin:/usr/sbin:/sbin", "LANG": "en_US.UTF-8"}
    live = WORK / f"stream-{time.time_ns()}.txt"
    with open(live, "w") as out:
        stream = subprocess.Popen(["/usr/bin/log", "stream", "--style", "compact", "--predicate", SANDBOX],
                                  stdout=out, stderr=subprocess.STDOUT)
    time.sleep(3)
    began = datetime.now()
    program = subprocess.Popen(["sandbox-exec", "-p", rule, *map(str, command)], env=env, cwd=WORK,
                               stdout=subprocess.PIPE, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
    try:
        said = program.communicate(timeout=20)[0]
    except subprocess.TimeoutExpired:
        program.kill()
        said = program.communicate()[0]
    time.sleep(8)
    stream.terminate()
    stream.wait()
    shown = subprocess.run(["/usr/bin/log", "show", "--style", "compact", "--predicate", SANDBOX, "--start",
                            f"{began:%Y-%m-%d %H:%M:%S}"], capture_output=True, text=True, errors="replace").stdout
    mine = re.compile(rf"\({program.pid}\)")
    lines = [line for line in live.read_text(errors="replace").splitlines() if mine.search(line)]
    print(f"{title}: exit {program.returncode}, {' '.join(said.decode(errors='replace').split())[-90:]!r}; "
          f"log stream {len(lines)}, log show {sum(bool(mine.search(line)) for line in shown.splitlines())}", flush=True)
    for line in lines[:4]:
        print("    ", line[:200])


def main():
    curl = ["-sS", "-o", "/dev/null", "-w", "%{http_code}", "https://models.syahi.sh/"]
    clip = WORK / "clip.wav"
    subprocess.run(["say", "-o", str(clip), "--data-format=LEI16@16000", "The report is ready."], check=True)
    sayso = Path("/Applications/Sayso.app/Contents/MacOS/Sayso")
    python = (ROOT / ".venv/bin/python").resolve()
    others = [path for path in (Path("/opt/homebrew/opt/curl/bin/curl"), Path("/opt/homebrew/bin/curl")) if path.exists()][:1]
    for round_ in (1, 2):
        print(f"--- round {round_}")
        one("Apple's curl, reported", REPORTED, "/usr/bin/curl", *curl)
        one("Apple's curl, denied", DENIED, "/usr/bin/curl", *curl)
        for other in others:
            one(f"{other}, reported", REPORTED, other, *curl)
        one("Python of the test environment, reported", REPORTED, python, "-c", ASK)
        one("Python of the test environment, denied", DENIED, python, "-c", ASK)
        one("Sayso, reported", REPORTED, sayso, "once", "--file", clip, "--print")
        one("Sayso, denied", DENIED, sayso, "once", "--file", clip, "--print")
    for path in ("/usr/bin/curl", str(python), *map(str, others)):
        print(path, " ".join(subprocess.run(["codesign", "-dv", path], capture_output=True, text=True).stderr.split())[:400])


if __name__ == "__main__":
    sys.exit(main())
