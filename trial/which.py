"""Which PortAudio the finished app takes when the Mac has others (trial, not for main).

    python trial/which.py /Applications/Sayso.app

The package's PortAudio, which has no cure, is put where people have such a library. For each place:
what Python's own search finds, what macOS says it loads for the app, and what the app says it has.
"""
import os
import subprocess
import sys
import tempfile
from pathlib import Path

APP = Path(sys.argv[1]).resolve()
INSIDE = APP / "Contents/Frameworks/_sounddevice_data/portaudio-binaries/libportaudio.dylib"
CURED = "revision 147dd72+sayso.1175"
OTHER = Path(sys.prefix) / "lib/python3.11/site-packages/_sounddevice_data/portaudio-binaries/libportaudio.dylib"
SEARCH = "import ctypes.util; print(ctypes.util.find_library('portaudio'))"


def ask(case, home, must_be_ours=True, there=None, **more):
    env = {name: value for name, value in os.environ.items() if not name.startswith("DYLD_")}
    env |= {"HOME": home, **more}
    found = subprocess.run([sys.executable, "-c", SEARCH], env=env, capture_output=True, text=True, timeout=60)
    ran = subprocess.run([APP / "Contents/MacOS/Sayso", "doctor"], env={**env, "DYLD_PRINT_LIBRARIES": "1"},
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=300)
    lines = ran.stdout.splitlines()
    loaded = [line.split("> ", 1)[-1] for line in lines if line.startswith("dyld[") and "libportaudio" in line]
    says = [line.split("sound_library", 1)[1].strip() for line in lines if "sound_library" in line]
    print(f"{case}\n    a search finds  {found.stdout.strip()}\n    macOS loads     {loaded}\n"
          f"    the app says    {says}", flush=True)
    good = len(says) == 1 and CURED in says[0] and {Path(name).resolve() for name in loaded} == {INSIDE}
    if there and found.stdout.strip() != str(there):
        print("    NOT WHAT I WANTED TO TRY: the search does not find the other one")
        return False
    if must_be_ours and not good:
        print("    WRONG: this is not the app's own")
    return good or not must_be_ours


def main():
    home = tempfile.mkdtemp()
    results = [ask("nothing else on the Mac", home)]
    for folder, more in ((Path(home) / "lib", {}), (Path("/usr/local/lib"), {}),
                         (Path("/opt/homebrew/lib"), {"DYLD_FALLBACK_LIBRARY_PATH": "/opt/homebrew/lib"})):
        other = folder / "libportaudio.dylib"
        if other.exists():
            sys.exit(f"{other} is there already")
        subprocess.run(["sudo", "mkdir", "-p", folder], check=True)
        subprocess.run(["sudo", "cp", OTHER, other], check=True)
        named = f"another one in {folder}" + "".join(f", {name} names that folder" for name in more)
        results.append(ask(named, home, there=other, **more))
        if folder == Path("/opt/homebrew/lib"):
            ask("for information: DYLD_LIBRARY_PATH names a folder with another one. macOS itself changes the file "
                "then", home, must_be_ours=False, DYLD_LIBRARY_PATH=str(folder))
        subprocess.run(["sudo", "rm", other], check=True)
    return all(results)


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
