"""The app's PortAudio is built with its makers' cure for a stop that hangs (packaging/portaudio).
Nothing is fetched or built here: made-up programs stand in for curl and CMake, and a made-up source
for PortAudio's."""
from __future__ import annotations

import hashlib
import io
import os
import re
import shutil
import subprocess
import sys
import tarfile
import types
from pathlib import Path

import pytest
from test_packaging import CURED, _load, _make_app

from sayso import cli, doctor

ROOT = Path(__file__).resolve().parent.parent
PACKAGING = ROOT / "packaging"
CURE = PACKAGING / "portaudio" / "stop-hang.patch"
SCRIPT = PACKAGING / "portaudio" / "build.sh"
WHEELS = "_sounddevice_data/portaudio-binaries/libportaudio.dylib"
CHANGED = ["src/hostapi/coreaudio/pa_mac_core.c", "src/hostapi/coreaudio/pa_mac_core_internal.h"]


def script() -> str:
    return SCRIPT.read_text(encoding="utf-8")


def of_the_script(name: str) -> str:
    return re.search(rf'^{name}="(.+)"$', script(), re.MULTILINE)[1]


@pytest.fixture(scope="module")
def check():
    return _load("sayso_check_bundle_portaudio", PACKAGING / "check_bundle.py")


# ---- build.sh -------------------------------------------------------------------------------------

def with_and_without_the_cure() -> tuple[dict[str, str], dict[str, str]]:
    """The two files the cure changes, before and after it, as far as the patch shows them: its lines
    stand where it says, with made-up lines in between."""
    before, after = {}, {}
    for line in CURE.read_text(encoding="utf-8").splitlines():
        if line.startswith("--- a/"):
            old, new = before[line[6:]], after[line[6:]] = [], []
        elif place := re.match(r"@@ -(\d+),", line):
            between = [f"/* line {n} */" for n in range(len(old) + 1, int(place[1]))]
            old += between
            new += between
        elif line[:1] in (" ", "-") and before:
            old.append(line[1:])
        if line[:1] in (" ", "+") and before and not line.startswith("+++ b/"):
            new.append(line[1:])
    return tuple({name: "\n".join(lines) + "\n" for name, lines in files.items()}
                 for files in (before, after))


CURL = """#!/bin/bash
echo "$@" >> "$LOG/curl"
while [ $# -gt 1 ]; do [ "$1" = --output ] && cp "$LOG/source.tgz" "$2"; shift; done
"""
CMAKE = """#!/bin/bash
printf '%s\\n' "$@" >> "$LOG/cmake"
if [ "$1" = -S ]; then cp -R "$2" "$LOG/built from"; mkdir "$4"; exit "$CONFIGURED"; fi
echo "a library" > "$2/libportaudio.dylib"; exit "$BUILT"
"""


def build(tmp_path, source: dict[str, str], known: bool = True, configured: int = 0, built: int = 0):
    """Run build.sh on a made-up source. `known`: the script has the check sums of the made-up files
    instead of PortAudio's. Returns how it ended, the folder with what the stand-ins saw, and the
    folder for the library."""
    log, out, temporary, bin_dir = (tmp_path / name for name in ("log", "out", "temporary", "bin"))
    for folder in (log, temporary, bin_dir):
        folder.mkdir()
    with tarfile.open(log / "source.tgz", "w:gz") as archive:
        for name, text in source.items():
            entry = tarfile.TarInfo(f"portaudio/{name}")
            entry.size = len(text.encode())
            archive.addfile(entry, io.BytesIO(text.encode()))
    for name, text in (("curl", CURL), ("cmake", CMAKE)):
        (bin_dir / name).write_text(text, encoding="utf-8")
        (bin_dir / name).chmod(0o755)
    (tmp_path / "a link").symlink_to(temporary)     # as the temporary folder of a Mac has one in its path
    here = tmp_path / "portaudio"
    shutil.copytree(SCRIPT.parent, here)
    if known:
        text = script().replace(of_the_script("SHA256"),
                                hashlib.sha256((log / "source.tgz").read_bytes()).hexdigest())
        for name, cured in with_and_without_the_cure()[1].items():
            ours = re.compile(rf"^[0-9a-f]{{64}}(?=  {re.escape(name)}$)", re.MULTILINE)
            text, times = ours.subn(hashlib.sha256(cured.encode()).hexdigest(), text)
            assert times == 1, name
        (here / "build.sh").write_text(text, encoding="utf-8")
    env = {**os.environ, "PATH": f"{bin_dir}:{os.environ['PATH']}", "TMPDIR": str(tmp_path / "a link"),
           "LOG": str(log), "CONFIGURED": str(configured), "BUILT": str(built)}
    ended = subprocess.run(["bash", str(here / "build.sh"), str(out)], env=env, capture_output=True,
                           text=True, check=False)
    assert list(temporary.iterdir()) == [], "it left something behind"
    return ended, log, out


def test_the_library_is_built_from_the_source_with_the_cure(tmp_path):
    before, after = with_and_without_the_cure()
    assert list(before) == CHANGED and before != after
    ended, log, out = build(tmp_path, {**before, "LICENSE.txt": "as it was\n"})
    assert ended.returncode == 0, ended.stdout + ended.stderr
    assert (out / "libportaudio.dylib").read_text() == "a library\n"
    assert {name: (log / "built from" / name).read_text() for name in after} == after
    assert (log / "built from" / "LICENSE.txt").read_text() == "as it was\n"
    assert of_the_script("URL") in (log / "curl").read_text().split()


def test_the_library_is_built_for_the_app(tmp_path, check):
    _, log, _ = build(tmp_path, with_and_without_the_cure()[0])
    asked = (log / "cmake").read_text().splitlines()
    oldest = re.search(r'"LSMinimumSystemVersion": "(.+?)"', (PACKAGING / "sayso.spec").read_text())[1]
    assert {"CMAKE_BUILD_TYPE=Release", "CMAKE_OSX_ARCHITECTURES=arm64",
            f"CMAKE_OSX_DEPLOYMENT_TARGET={oldest}"} <= set(asked)
    flags = next(line for line in asked if line.startswith("CMAKE_C_FLAGS=")).split("=", 1)[1].split()
    # What the check of the bundle looks for is what PortAudio will say about itself.
    assert f"-DPA_GIT_REVISION={of_the_script('REVISION')}" in flags
    assert check.PORTAUDIO_CURED[0] == f"revision {of_the_script('REVISION')}".encode()
    # Its error texts name its source files, and the folder they are in must not go along.
    folder = Path(asked[asked.index("-S") + 1])
    assert f"-ffile-prefix-map={folder.parent}/=" in flags and folder == folder.resolve()


def test_another_source_is_not_built(tmp_path):
    """The script as it is, with its own check sum, is given something else."""
    ended, log, out = build(tmp_path, with_and_without_the_cure()[0], known=False)
    assert ended.returncode != 0 and "source.tgz: FAILED" in ended.stdout
    assert not out.exists() and not (log / "cmake").exists()


def moved(files):
    return {name: "/* one line more */\n" + text for name, text in files.items()}


def changed(files):
    """One line that the cure leaves alone, right beside one that it changes."""
    beside = "    PaMacCoreStream *stream = (PaMacCoreStream *) inRefCon;\n    UInt32 isRunning;"
    return {name: text.replace(beside, "/* new */" + beside) for name, text in files.items()}


@pytest.mark.parametrize("other", [moved, changed, lambda files: with_and_without_the_cure()[1]],
                         ids=["moved by a line", "changed beside the cure", "cured already"])
def test_the_cure_has_to_fit_exactly(tmp_path, other):
    source = with_and_without_the_cure()[0]
    assert other(source) != source
    ended, log, out = build(tmp_path, other(source))
    assert ended.returncode != 0 and "with fuzz" not in ended.stdout, ended.stdout
    assert not out.exists() and not (log / "cmake").exists()


@pytest.mark.parametrize("fails", [{"configured": 1}, {"built": 1}])
def test_a_build_that_fails_leaves_no_library(tmp_path, fails):
    ended, _, out = build(tmp_path, with_and_without_the_cure()[0], **fails)
    assert ended.returncode != 0 and not out.exists()


# ---- its way into the app -------------------------------------------------------------------------

@pytest.mark.parametrize("fails", [False, True])
def test_the_app_is_built_after_its_portaudio_and_never_without(tmp_path, fails):
    """The real build_dmg.sh in a made-up checkout. Its uv says what it was asked and ends it."""
    packaging, old = tmp_path / "packaging", tmp_path / "build" / "portaudio" / "libportaudio.dylib"
    (packaging / "portaudio").mkdir(parents=True)
    old.parent.mkdir(parents=True)
    old.write_text("from the last build")
    for name in ("build_dmg.sh", "dmg.sh"):
        shutil.copy(PACKAGING / name, packaging / name)
    log = tmp_path / "log"
    for path, *lines in (
            (packaging / "portaudio" / "build.sh", f'echo "portaudio $1" >> "{log}"',
             f'if [ -e "{old}" ]; then echo "an old one is there" >> "{log}"; fi', f"exit {int(fails)}"),
            (tmp_path / "bin" / "uv", f'echo "uv $*" >> "{log}"', "exit 7")):
        path.parent.mkdir(exist_ok=True)
        path.write_text("\n".join(["#!/bin/bash", *lines]) + "\n")
        path.chmod(0o755)
    env = {**os.environ, "PATH": f"{tmp_path / 'bin'}:{os.environ['PATH']}"}
    ended = subprocess.run(["bash", str(packaging / "build_dmg.sh")], env=env, capture_output=True,
                           text=True, check=False)
    did = log.read_text().splitlines()
    assert did[0] == f"portaudio {tmp_path.resolve()}/build/portaudio"
    if fails:
        assert ended.returncode == 1 and len(did) == 1
    else:
        assert ended.returncode == 7 and len(did) == 2 and " pyinstaller packaging/sayso.spec " in did[1]


def spec_swaps(root: Path, binaries: list) -> list:
    """The spec's own lines, run on a list as PyInstaller makes it: name in the app, source, kind."""
    spec = (PACKAGING / "sayso.spec").read_text(encoding="utf-8")
    code = spec[spec.index("PORTAUDIO = "):spec.index("# The sounddevice wheel holds")]
    a = types.SimpleNamespace(binaries=binaries)
    exec(compile(code, "sayso.spec", "exec"), {"a": a, "ROOT": root, "Path": Path})
    return a.binaries


def test_the_wheels_portaudio_makes_way_for_ours(tmp_path):
    ours = tmp_path / "build" / "portaudio" / "libportaudio.dylib"
    ours.parent.mkdir(parents=True)
    ours.write_text("ours")
    other = ("libwhisper.dylib", "/wheel/libwhisper.dylib", "BINARY")
    assert spec_swaps(tmp_path, [(WHEELS, "/wheel/libportaudio.dylib", "BINARY"), other]) == [
        other, ("libportaudio.dylib", str(ours), "BINARY")]


def test_no_app_is_packed_without_our_portaudio(tmp_path):
    with pytest.raises(SystemExit, match="packaging/portaudio/build.sh"):
        spec_swaps(tmp_path, [(WHEELS, "/wheel/libportaudio.dylib", "BINARY")])


@pytest.mark.skipif(sys.platform != "darwin", reason="other systems look elsewhere")
@pytest.mark.parametrize("place, found", [("libportaudio.dylib", "app"), (WHEELS, "home/lib")])
def test_the_app_takes_its_own_portaudio_before_another_on_the_mac(tmp_path, place, found):
    """sounddevice first asks for any PortAudio, and PyInstaller has the top of the app looked at
    before the Mac's own folders. In the folder of the wheel it would only come after those."""
    for file in (tmp_path / "app" / place, tmp_path / "home" / "lib" / "libportaudio.dylib"):
        file.parent.mkdir(parents=True)
        file.write_text("a library")
    ask = ("import ctypes.util, pathlib, runpy, sys, PyInstaller; sys._MEIPASS = sys.argv[1]; "
           "runpy.run_path(pathlib.Path(PyInstaller.__file__).parent / 'loader' / 'pyimod03_ctypes.py'); "
           "print(ctypes.util.find_library('portaudio'))")
    env = {name: value for name, value in os.environ.items() if not name.startswith("DYLD_")}
    said = subprocess.run([sys.executable, "-c", ask, str(tmp_path / "app")], cwd=tmp_path,
                          env={**env, "HOME": str(tmp_path / "home")}, capture_output=True, text=True,
                          check=True).stdout
    assert said.strip() == str(tmp_path / found / "libportaudio.dylib")


# ---- the check of the built app -------------------------------------------------------------------

LACKS = "PortAudio lacks the cure for a stop that hangs (packaging/portaudio): Contents/"


def test_an_app_with_the_cured_portaudio_passes(check, tmp_path):
    assert check.problems(_make_app(tmp_path)) == []


@pytest.mark.parametrize("library", [
    b"PortAudio V19.7.0-devel, revision unknown",       # the one of the wheel
    CURED.replace(b"PortAudio.CoreAudio.startStop", b""),   # says it is ours, without the cure's code
    CURED.replace(b"sayso", b"other"),                  # the cure's code, and nobody knows from where
], ids=["the wheel's", "the mark alone", "the code alone"])
def test_an_app_with_another_portaudio_fails(check, tmp_path, library):
    app = _make_app(tmp_path)
    assert (app / "Contents/Resources/libportaudio.dylib").read_bytes() == CURED != library
    (app / "Contents/Resources/libportaudio.dylib").write_bytes(library)
    assert check.problems(app) == [f"{LACKS}Resources/libportaudio.dylib"]


def test_another_portaudio_beside_the_cured_one_fails(check, tmp_path):
    """One that is looked at before the cured one, and one that is looked at after it."""
    app = _make_app(tmp_path)
    others = [f"Frameworks/{WHEELS}", "Resources/old/libportaudio.dylib"]
    for other in others:
        (app / "Contents" / other).parent.mkdir(parents=True)
        (app / "Contents" / other).write_bytes(b"PortAudio V19.7.0-devel, revision unknown")
    assert check.problems(app) == [LACKS + other for other in others]


def test_an_app_without_portaudio_fails(check, tmp_path):
    app = _make_app(tmp_path)
    (app / "Contents/Resources/libportaudio.dylib").unlink()
    assert check.problems(app) == ["PortAudio is missing from the bundle"]


def test_the_check_looks_for_code_that_only_the_cure_brings(check):
    queue = check.PORTAUDIO_CURED[1].decode()
    lines = [line for line in CURE.read_text(encoding="utf-8").splitlines() if queue in line]
    assert lines and all(line.startswith("+") for line in lines)


def test_the_build_asks_the_app_itself_which_portaudio_it_loads():
    """In both apps. The check of the bundle reads files. This is the one that runs."""
    flow = (ROOT / ".github" / "workflows" / "build.yml").read_text(encoding="utf-8")
    for step, output in (("Smoke test the bundled binary", "doctor.txt"),
                         ("Smoke test the offline app", "doctor-offline.txt")):
        lines = flow.split(f"- name: {step}\n")[1].split("\n      - ")[0].splitlines()
        asked = f'          grep -qF "revision {of_the_script("REVISION")}" {output}'
        assert asked in lines[next(i for i, line in enumerate(lines) if f"doctor > {output}" in line):], step


# ---- what Sayso and the pages say -----------------------------------------------------------------

def test_doctor_names_the_portaudio_it_loaded(monkeypatch, capsys):
    text = "PortAudio V19.7.0-devel, revision 147dd72+sayso.1175"
    monkeypatch.setattr(doctor, "run_checks", lambda cfg: [])
    monkeypatch.setitem(sys.modules, "sounddevice",
                        types.SimpleNamespace(get_portaudio_version=lambda: (1246976, text)))
    assert cli.main(["doctor"]) == 0
    assert capsys.readouterr().out == f"ok   sound_library    {text}\n"


def test_doctor_goes_on_when_portaudio_cannot_be_loaded(monkeypatch, capsys):
    monkeypatch.setattr(doctor, "run_checks", lambda cfg: [])
    monkeypatch.setitem(sys.modules, "sounddevice", None)   # as if it could not be imported
    assert cli.main(["doctor"]) == 0
    assert capsys.readouterr().out.startswith("WARN sound_library    could not be loaded: ")


def test_the_notices_say_what_is_changed_and_where_the_source_is():
    notices = (ROOT / "THIRD_PARTY_NOTICES.md").read_text(encoding="utf-8")
    section = notices.split("### sounddevice 0.5.6 and PortAudio\n")[1].split("\n### ")[0]
    commit = re.search(r"/commit/([0-9a-f]{40})", CURE.read_text(encoding="utf-8"))[1]
    for words in (of_the_script("URL"), commit, "packaging/portaudio/stop-hang.patch",
                  "Copyright (c) 1999-2006 Ross Bencina and Phil Burk", "licenses/MIT.txt"):
        assert words in section, words


def test_a_new_sounddevice_is_looked_at_before_it_goes_into_the_app():
    """The app has its Python code and our PortAudio, which has to be the same version as in its
    wheel. A new one may also bring the cure, and then packaging/portaudio can go."""
    lock = (ROOT / "uv.lock").read_text(encoding="utf-8")
    assert '\nname = "sounddevice"\nversion = "0.5.6"\n' in lock, (
        'see "PortAudio is built here" in packaging/README.md')
    assert "\n## PortAudio is built here\n" in (PACKAGING / "README.md").read_text(encoding="utf-8")
