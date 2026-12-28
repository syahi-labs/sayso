"""The release checks that need no person, in one go, on one of GitHub's Macs.

    uv run python release_checks.py [--plant]

They are the rows "Bundle check" to "Files on disk" of docs/maintainers.md, "4. Release checks", with
their own commands. It starts in a checkout of the commit that the disk images were built from, with
Sayso.dmg and Sayso-offline.dmg in dist/, their apps in dist/ and dist/offline/, and Sayso.app in
/Applications. It is not for a Mac that somebody uses: the first run moves the pointer, presses keys
and lets Sayso listen for a moment.

Every check ends with one line, "passed" or "FAILED" and what was seen. The program ends with 1 when
one of them failed. With --plant every check gets something wrong to find: then every line has to
say FAILED, and name it.
"""
from __future__ import annotations

import functools
import os
import re
import shutil
import stat
import struct
import subprocess
import sys
import tempfile
import time
import traceback
import wave
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import NamedTuple

ROOT = Path.cwd()
WORK = Path(tempfile.mkdtemp()).resolve()
APP, OFFLINE_APP = ROOT / "dist/Sayso.app", ROOT / "dist/offline/Sayso.app"
PROGRAM = "Contents/MacOS/Sayso"
MODEL = "Contents/Resources/models/ggml-large-v3-turbo-q5_0.bin"
OUR_HOST = "models.syahi.sh"
# The two rules of docs/maintainers.md, word for word, and one that forbids nothing (to plant).
NO_NETWORK = "(version 1)(allow default)(deny network-outbound)"
REPORTED = "(version 1)(allow default)(allow network-outbound (with report))"
ANYTHING = "(version 1)(allow default)"
PAGES = ("README.md", "README.hi.md", "docs/install.md", "packaging/README.md")
STARTED = time.monotonic()


class Fault(Exception):
    """What a check found. Its text ends the line of that check."""


class Said(NamedTuple):
    code: int
    out: str
    err: str
    seconds: float

    def why(self) -> str:
        """The line that says what went wrong, else the last one."""
        lines = [line.strip() for line in (self.out + self.err).splitlines() if line.strip()] or ["it said nothing"]
        return next((line for line in lines if re.match(r"\w*Error: |.*FAILED", line)), lines[-1])


def note(text: str) -> None:
    print(f"{time.monotonic() - STARTED:7.1f} s  {text}", flush=True)


def run(*command, seconds: float = 600, env: dict | None = None) -> Said:
    words = [str(word) for word in command]
    note("$ " + " ".join(words)[:500])
    began = time.monotonic()
    try:
        done = subprocess.run(words, capture_output=True, text=True, errors="replace", env=env,
                              stdin=subprocess.DEVNULL, timeout=seconds)
    except subprocess.TimeoutExpired:
        raise Fault(f"{Path(words[0]).name} had not ended after {seconds:.0f} seconds") from None
    said = Said(done.returncode, done.stdout, done.stderr, time.monotonic() - began)
    for text in (said.out, said.err):
        if text.strip():
            print(text.rstrip()[-6000:], flush=True)
    note(f"exit {said.code} after {said.seconds:.1f} s")
    return said


def folder(name: str) -> Path:
    made = WORK / name
    made.mkdir(parents=True)
    return made


def as_at_home(home: Path, temp: Path = WORK) -> dict[str, str]:
    """The environment of a person's Mac. onnxruntime keeps its usage data to itself when it sees the
    variables of a test machine, so with them the checks would say nothing about other Macs."""
    return {"HOME": str(home), "TMPDIR": str(temp), "PATH": "/usr/bin:/bin:/usr/sbin:/sbin",
            "LANG": "en_US.UTF-8"}


# ---- made-up sentences, spoken by macOS ----------------------------------------------------------

SHORT = "The Kavya Labs report is ready. Please send it to Meera before lunch tomorrow."
HINDI = "कल सुबह ग्यारह बजे मीटिंग है। रिपोर्ट आज शाम तक भेज दीजिए।"
LONG = """Good morning, everybody. The new office opens on the first Monday of March. Every room has a
    large window and a small balcony. The kitchen is on the second floor, next to the stairs. Please
    bring your own cup, because the old ones are still in boxes. Meera will explain the new doors, and
    Kabir will explain the lights. The garden needs water twice a week, and more in the summer. On
    Tuesday the painters come back for the blue wall. Nobody should park a bicycle in front of the
    gate. The library has many books, and most of them are about bridges. If the lift stops, press the
    yellow button and wait for a voice. The coffee machine takes four minutes in the morning. Our
    neighbours make wooden toys, and they are happy to show them. The train to the city leaves every
    hour until midnight. The post arrives before ten, and the parcels stay at the front desk. In the
    winter we close the big windows at five. The small meeting room has a green door and a round
    table. Somebody left an umbrella on the roof, so please ask at the desk. The cook makes soup on
    Wednesday and fresh bread on Thursday. There is a quiet room on the top floor for long calls. On
    Friday we eat together, and somebody will play the violin. Thank you for your patience, and see
    you in the garden."""


class Clip(NamedTuple):
    name: str
    file: Path
    seconds: float
    words: tuple[str, ...]   # they have to be in the text, from its first sentence to its last


def length(file: Path) -> float:
    with wave.open(str(file)) as sound:
        return sound.getnframes() / sound.getframerate()


@functools.cache
def clip(name: str) -> Clip:
    voice, text, words = {
        "short": ("Samantha", SHORT, ("report", "ready", "lunch", "tomorrow")),
        "Hindi": ("Lekha", HINDI, ("सुबह", "शाम")),
        "long": ("Samantha", LONG, ("office", "kitchen", "bicycle", "umbrella", "violin", "patience")),
    }[name]
    file = WORK / f"{name}.wav"
    said = run("say", "-v", voice, "-o", file, "--data-format=LEI16@16000", " ".join(text.split()))
    if said.code:
        raise RuntimeError(f"say made no clip: {said.why()}")
    note(f"the {name} clip has {length(file):.0f} seconds")
    return Clip(name, file, length(file), words)


def twice(once: Clip) -> Clip:
    file = once.file.with_stem(once.file.stem + "-twice")
    with wave.open(str(once.file)) as sound, wave.open(str(file), "wb") as longer:
        longer.setparams(sound.getparams())
        longer.writeframes(sound.readframes(sound.getnframes()) * 2)
    return Clip(once.name, file, length(file), once.words)


def dictate(app: Path, home: Path, spoken: Clip, rule: str, *settings: str) -> Said:
    """One clip through the app. No text, or one without its words, is a fault."""
    said = run("sandbox-exec", "-p", rule, app / PROGRAM, "once", "--file", spoken.file, "--print",
               *settings, env=as_at_home(home))
    if said.code:
        raise Fault(f"no text for the {spoken.name} clip, exit {said.code}: {said.why()}")
    missing = [word for word in spoken.words if word not in said.out.lower()]
    if missing and not settings:
        raise Fault(f"the text of the {spoken.name} clip lacks {', '.join(missing)}: {said.out.strip()[:200]}")
    return said


# ---- who asks the network for what ---------------------------------------------------------------

# Everything but the answers of the servers and the bare receipts for them: a download has so many
# of those that some packets would get lost.
WANTED = ("udp or ip6 or icmp or tcp[tcpflags] & tcp-syn != 0 or (not src port 443 and "
          "ip[2:2] - ((ip[0] & 0xf) << 2) - ((tcp[12] & 0xf0) >> 2) != 0)")


class Packets:
    """The packets of this Mac, each with the program that it belongs to. A question to the name
    server belongs to the program that wanted the name."""

    def __init__(self, name: str) -> None:
        self.file, self.said = WORK / f"{name}.pcapng", WORK / f"{name}.tcpdump.txt"

    def __enter__(self) -> Packets:
        subprocess.run(["sudo", "-n", "sysctl", "debug.bpf_maxbufsize=16777216"], check=True)
        with open(self.said, "w") as said:
            self.tcpdump = subprocess.Popen(["sudo", "-n", "/usr/sbin/tcpdump", "-i", "pktap,all", "-n",
                                             "-B", "16384", "-w", str(self.file), WANTED], stderr=said)
        until = time.monotonic() + 30
        while "listening on" not in self.said.read_text():
            if self.tcpdump.poll() is not None or time.monotonic() > until:
                raise RuntimeError(f"tcpdump does not listen: {self.said.read_text()}")
            time.sleep(0.2)
        return self

    def __exit__(self, *_) -> None:
        time.sleep(2)   # the last packets are still on their way
        subprocess.run(["sudo", "-n", "pkill", "-INT", "-x", "tcpdump"], check=True)
        self.tcpdump.wait(60)
        subprocess.run(["sudo", "-n", "chmod", "a+r", str(self.file)], check=True)
        said = self.said.read_text()
        note("tcpdump: " + ", ".join(said.strip().splitlines()[-3:]))
        self.lost = int(re.search(r"(\d+) packets dropped by kernel", said)[1])

    def of(self, program: str) -> dict[str, str]:
        """The connections of a program: each with the name of the server, "" when it gave none.
        A name that it only looked up counts too."""
        if self.lost:
            raise Fault(f"{self.lost} packets got lost, so nobody can say what was in them")
        read = subprocess.run(["/usr/sbin/tcpdump", "-r", str(self.file), "-n", "-x", "-k", "NPD",
                               "-Q", f"proc = {program} or eproc = {program}"],
                              capture_output=True, text=True, errors="replace")
        if read.returncode:
            raise RuntimeError(f"tcpdump cannot read what it wrote: {read.stderr}")
        sent: dict[str, bytes] = {}
        found: dict[str, str] = {}
        for packet in re.split(r"\n(?=\d\d:\d\d:\d\d)", read.stdout):
            head, _, dump = packet.partition("\n")
            line = re.match(r"\S+ \(.*?\b(in|out)\b.*?\) IP6? (\S+) > (\S+): (.*)", head)
            if not line:
                if head.strip():
                    found[head.strip()[:160]] = ""   # nothing of a program may go unseen
                continue
            way, source, target, rest = line.groups()
            name = re.search(r"\s(?:A|AAAA|HTTPS|Type65)\? (\S+)\. ", rest)
            if name:
                found[f"the name {name[1]}"] = name[1]
            elif way == "out" and not target.endswith(".53"):
                both = f"{source} > {target}"
                sent[both] = sent.get(both, b"") + inside(bytes.fromhex(
                    "".join(re.sub(r"^\s*0x\w+:", "", row).replace(" ", "") for row in dump.splitlines())))
        for both, data in sent.items():
            found[both] = ", ".join(sorted(greeted(data)))
        for where, name in found.items():
            note(f"{program}: {where}  {name or '(no name)'}")
        return found


def inside(packet: bytes) -> bytes:
    """What an IPv4 packet carries for the program at the other end."""
    if packet[:1] and packet[0] >> 4 == 4 and packet[9] == 6:
        start = (packet[0] & 15) * 4
        return packet[start + (packet[start + 12] >> 4) * 4:struct.unpack_from(">H", packet, 2)[0]]
    return b""


def greeted(sent: bytes) -> set[str]:
    """The server names in the greetings that begin an https connection. They are not encrypted."""
    names = set()
    for at in range(min(len(sent), 20_000) - 9):
        kind, whole, some, sort, size = struct.unpack_from(">HHHBH", sent, at)
        if kind == sort == 0 and 3 < size < 254 and whole - 2 == some == size + 3:
            name = sent[at + 9:at + 9 + size]
            if len(name) == size and re.fullmatch(rb"[A-Za-z0-9.-]+", name):
                names.add(name.decode())
    return names


def reports(since: datetime, program: str) -> list[str]:
    """The sandbox's own reports about the connections of a program, from macOS's log."""
    shown = subprocess.run(["/usr/bin/log", "show", "--style", "compact", "--predicate",
                            'sender == "Sandbox"', "--start", f"{since:%Y-%m-%d %H:%M:%S}"],
                           capture_output=True, text=True, errors="replace").stdout
    found = [line for line in shown.splitlines()
             if "network-outbound" in line and re.search(rf"\b{program}\(\d+\)", line)]
    for line in found:
        note(line)
    note(f"{len(found)} reports of the sandbox about {program}")
    return found


def call(rule: str) -> Said:
    """A program that does ask our server for something."""
    return run("sandbox-exec", "-p", rule, "/usr/bin/curl", "-sS", "-o", "/dev/null", "-w", "%{http_code}\n",
               "-m", "30", f"https://{OUR_HOST}/")


# ---- the checks ----------------------------------------------------------------------------------

def bundle(app: Path) -> str:
    said = run("uv", "run", "--group", "build", "python", "packaging/check_bundle.py", app,
               "--require-whispercpp", "--require-llama")
    if said.code or not said.out.startswith("bundle check ok"):
        raise Fault(" ".join(said.out.split())[:400] or said.why())
    seal = run("codesign", "--verify", "--deep", "--strict", "--verbose=2", app)   # sees any added or changed file
    if seal.code:
        why = [line for line in (seal.out + seal.err).splitlines() if line and not line.startswith("--")]
        raise Fault(f"the signature is broken: {'; '.join(why)[:600]}")
    return "bundle check ok, the signature is whole"


def self_test(app: Path, *more: str) -> str:
    said = run(app / PROGRAM, "selftest", "--expect-stub", "--expect-whispercpp", "--expect-llama", *more,
               env=as_at_home(folder(f"self-test-{time.time_ns()}")))
    if said.code or "selftest ok" not in said.out or "telemetry off" not in said.out:
        raise Fault(said.why())
    return "selftest ok, usage data of onnxruntime off"


def window_self_test(app: Path) -> str:
    said = run(app / PROGRAM, "selftest", "--ui", env=as_at_home(folder(f"self-test-{time.time_ns()}")))
    if said.code or "selftest ui ok" not in said.out:
        raise Fault(said.why())
    return "selftest ui ok"


def pages() -> dict[str, str]:
    return {name: (ROOT / name).read_text("utf-8") for name in PAGES}


def size(image: Path, written: dict[str, str]) -> str:
    real = image.stat().st_size / 1e6
    offline = "offline" in image.name
    for page, text in written.items():
        said = [int(number) for one, other, number in re.findall(
            r"(?:Sayso(-offline)?\.dmg`(?: is| \|)? ?\(?|(offline) installer is )(?:about|करीब) (\d+) MB", text)
            if bool(one or other) == offline]
        if not said:
            raise Fault(f"{page} names no size for {image.name}, which has {real:.1f} MB")
        wrong = [number for number in said if abs(number - real) >= 1]
        if wrong:
            raise Fault(f"{image.name} has {real:.1f} MB, but {page} says about {wrong[0]} MB")
    return f"{real:.1f} MB ({image.stat().st_size} bytes), as {len(written)} pages say"


def offline(app: Path, home: Path, clips: tuple[str, ...], rule: str) -> str:
    if call(ANYTHING).code:
        raise Fault("this Mac has no network at all, so nothing is shown")
    if call(rule).code == 0:
        raise Fault("the network was not cut off: curl got an answer under the same rule")
    for name in clips:
        dictate(app, home, clip(name), rule)
    return f"text for {', '.join(f'{name} ({clip(name).seconds:.0f} s)' for name in clips)}; curl got nowhere"


def no_connection(app: Path, home: Path) -> str:
    began = datetime.now()
    spoken = clip("long")
    with Packets("no-connection") as packets:
        call(REPORTED)
        while (said := dictate(app, home, spoken, REPORTED)).seconds < 60:
            spoken = twice(spoken)   # this Mac is quicker: Sayso has to live over a minute
        call(REPORTED)
    calls = [name for where, name in packets.of("curl").items() if ">" in where]
    if calls.count(OUR_HOST) < 2:
        raise Fault(f"the packets do not show curl before and after Sayso: {calls}")
    asked = packets.of("Sayso")
    if asked:
        raise Fault(f"Sayso asked for {names(asked)}")
    told = reports(began, "Sayso")
    if told:
        raise Fault(f"the sandbox reported a connection of Sayso: {told[0]}")
    if (home / "Library/Application Support/Microsoft").exists():
        raise Fault("onnxruntime keeps usage data in Library/Application Support/Microsoft")
    curls = sum("remote:" in line for line in reports(began, "curl"))
    return (f"{said.seconds:.0f} s without a packet or a report of Sayso; curl before and after it was seen "
            f"2 times in the packets and {curls} times in the reports")


def names(asked: dict[str, str]) -> str:
    return ", ".join(sorted({name or where for where, name in asked.items()}))


def first_run(start: Callable[[], None]) -> str:
    began = datetime.now()
    with Packets("first-run") as packets:
        start()
    asked = packets.of("Sayso")
    told = reports(began, "Sayso")
    if not asked:
        raise Fault("nothing was seen of the download, so the check is blind")
    if names(asked) != OUR_HOST:
        raise Fault(f"Sayso asked for {names(asked)}")
    return f"only {OUR_HOST}, seen {len(asked)} times in the packets and {len(told)} times in the reports"


def the_guide() -> None:
    """A person's first minutes with the app: packaging/first_run.py, with the rule that reports."""
    tools, homes = folder("tools"), folder("homes")
    shutil.copy(ROOT / "packaging/first_run.py", tools)
    hidden = (ROOT / "packaging/plain_mac.sb").read_text("utf-8")
    (tools / "plain_mac.sb").write_text(hidden + "(allow network-outbound (with report))\n", "utf-8")
    said = run(sys.executable, tools / "first_run.py", "/Applications/Sayso.app", "--on-this-mac",
               env=as_at_home(Path.home(), temp=homes))
    if said.code:
        raise Fault(f"the first run did not get to its end: {said.why()}")


def home_of_the_first_run() -> Path:
    settings = list((WORK / "homes").glob("*/.config/sayso/config.toml"))
    if not settings:
        raise Fault("there is no home folder of a first run")
    return settings[0].parents[2]


def modes(*files: Path) -> str:
    for file in files:
        if not file.exists():
            raise Fault(f"{file.name} is not there")
        mode = stat.S_IMODE(file.stat().st_mode)
        note(f"{mode:04o} {file}")
        if mode != 0o600:
            raise Fault(f"{file.name} has mode {mode:04o}, so other accounts can open it")
    return f"0600: {', '.join(sorted({file.name for file in files}))}"


# ---- something wrong for every check to find -----------------------------------------------------

def spoiled(app: Path, name: str, spoil: Callable[[Path], object]) -> Path:
    """A changed copy of an app. It takes no room: both share what is the same."""
    copy = folder(name) / "Sayso.app"
    subprocess.run(["cp", "-cR", str(app), str(copy)], check=True)
    spoil(copy)
    return copy


def without(pattern: str, unless: str = "?") -> Callable[[Path], None]:
    def spoil(app: Path) -> None:
        gone = [path for path in app.rglob(pattern) if unless not in path.parts]
        for path in gone:
            path.unlink()
        note(f"planted: {len(gone)} files {pattern} taken out")
    return spoil


def with_another_library(app: Path) -> None:
    shutil.copy(next(app.rglob("libportaudio*.dylib")), app / "Contents/Frameworks/libextra.dylib")


def with_usage_data(app: Path) -> None:
    """onnxruntime looks for another variable than the one that Sayso sets."""
    for path in app.rglob("*onnxruntime*"):
        if path.suffix in (".so", ".dylib") and path.is_file() and not path.is_symlink():
            data = path.read_bytes()
            if b"ORT_DISABLE_TELEMETRY" in data:
                path.write_bytes(data.replace(b"ORT_DISABLE_TELEMETRY", b"ORT_DISABLE_TELEMETRX"))
                subprocess.run(["codesign", "--force", "--sign", "-", str(path)], check=True)
                note(f"planted: usage data on in {path.name}")


def bigger(image: Path) -> Path:
    copy = folder("bigger") / image.name
    subprocess.run(["cp", "-c", str(image), str(copy)], check=True)
    with copy.open("ab") as file:
        file.write(bytes(5_000_000))
    return copy


def a_model_from_elsewhere() -> None:
    dictate(APP, folder("elsewhere"), clip("short"), REPORTED,
            "--set", "stt.backend=whisper", "--set", "stt.whisper_model=tiny")


def open_to_all(file: Path) -> Path:
    dictate(OFFLINE_APP, file.parents[3], clip("short"), NO_NETWORK)
    file.chmod(0o644)
    return file


# ---- the list ------------------------------------------------------------------------------------

HISTORY = ".local/share/sayso/history.jsonl"
SETTINGS = (".config/sayso/config.toml", ".config/sayso/vocabulary.txt")


class Check(NamedTuple):
    what: str
    look: Callable[[], str]
    planted: Callable[[], str]
    named: str   # words that a planted fault has to be named with


CHECKS = (
    Check("1 bundle check, Sayso.dmg", lambda: bundle(APP),
          lambda: bundle(spoiled(APP, "library", with_another_library)), "unexpected dylib"),
    Check("1 bundle check, Sayso-offline.dmg", lambda: bundle(OFFLINE_APP),
          lambda: bundle(spoiled(OFFLINE_APP, "note", lambda app: (app / "Contents/Resources/note.txt").touch())),
          "note.txt"),
    Check("1 self test, Sayso.dmg", lambda: self_test(APP),
          lambda: self_test(spoiled(APP, "no-metal", without("libggml-metal*", unless="llama_cpp"))),
          "whisper.cpp is not usable"),
    Check("1 self test, Sayso-offline.dmg", lambda: self_test(OFFLINE_APP, "--expect-bundled-model"),
          lambda: self_test(spoiled(OFFLINE_APP, "no-model", lambda app: (app / MODEL).unlink()),
                            "--expect-bundled-model"), "is not inside the app"),
    Check("1 window self test, Sayso.dmg", lambda: window_self_test(APP),
          lambda: window_self_test(spoiled(APP, "no-sound", without("_AVFoundation*.so"))), "AVFoundation"),
    Check("1 window self test, Sayso-offline.dmg", lambda: window_self_test(OFFLINE_APP),
          lambda: window_self_test(spoiled(OFFLINE_APP, "no-quartz", without("_coregraphics*.so"))), "Quartz"),
    Check("1 size, Sayso.dmg", lambda: size(ROOT / "dist/Sayso.dmg", pages()),
          lambda: size(bigger(ROOT / "dist/Sayso.dmg"), pages()), "README.md says about"),
    Check("1 size, Sayso-offline.dmg", lambda: size(ROOT / "dist/Sayso-offline.dmg", pages()),
          lambda: size(ROOT / "dist/Sayso-offline.dmg",
                       pages() | {"README.hi.md": pages()["README.hi.md"].replace("609", "906")}),
          "README.hi.md says about 906"),
    Check("2 offline, Sayso-offline.dmg",
          lambda: offline(OFFLINE_APP, folder("offline"), ("short", "Hindi", "long"), NO_NETWORK),
          lambda: offline(OFFLINE_APP, folder("offline"), ("short",), ANYTHING), "was not cut off"),
    Check("3 no connection in local mode", lambda: no_connection(OFFLINE_APP, folder("local")),
          lambda: no_connection(spoiled(OFFLINE_APP, "usage-data", with_usage_data), folder("local")),
          "microsoft.com"),
    Check("4 first run asks only our server", lambda: first_run(the_guide),
          lambda: first_run(a_model_from_elsewhere), "huggingface.co"),
    Check("2 offline after the first run, Sayso.dmg",
          lambda: offline(APP, home_of_the_first_run(), ("short",), NO_NETWORK),
          lambda: offline(APP, folder("no-model-yet"), ("short",), NO_NETWORK), "no text for the short clip"),
    Check("5 files that only their owner can open",
          lambda: modes(WORK / "offline" / HISTORY, WORK / "local" / HISTORY,
                        *(home_of_the_first_run() / name for name in SETTINGS)),
          lambda: modes(open_to_all(folder("modes") / HISTORY)), "has mode 0644"),
)


def carry_out(checks: tuple[Check, ...]) -> int:
    """Every check, one line for each, and 1 if one of them failed."""
    plant = "--plant" in sys.argv[1:]
    lines = []
    for check in checks:
        print(f"::group::{check.what}", flush=True)
        try:
            result, why = "passed", (check.planted if plant else check.look)()
        except Fault as fault:
            result, why = "FAILED", str(fault)
        except Exception:  # noqa: BLE001 - one check that breaks must not hide the others
            traceback.print_exc()
            result, why = "FAILED", "the check itself broke, see above"
        print("::endgroup::", flush=True)
        if plant:
            why += "  [the planted fault, noticed]" if check.named in why else "  [the planted fault was NOT NOTICED]"
        lines.append((result, check.what, why))
        note(f"{result}  {check.what}: {why}")
    print("\n" + "\n".join(f"{result}  {what}: {why}" for result, what, why in lines))
    if plant:
        print(f"\n{sum(why.endswith(', noticed]') for *_, why in lines)} of {len(lines)} planted faults were noticed")
    note("the end")
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        mac = subprocess.run(["sw_vers", "-productVersion"], capture_output=True, text=True).stdout.strip()
        with open(summary, "a", encoding="utf-8") as out:
            out.write(f"macOS {mac}{', with a planted fault for every check' if plant else ''}\n\n"
                      "| | Check | What was seen |\n|---|---|---|\n")
            out.writelines(f"| {result} | {what} | {why.replace('|', '/')} |\n" for result, what, why in lines)
    return int(any(result == "FAILED" for result, _, _ in lines))


if __name__ == "__main__":
    sys.exit(carry_out(CHECKS))
