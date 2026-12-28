"""Is the prebuilt llama-cpp-python that Sayso ships the same as one built from its source archive?

    uv run python wheel_check.py [--plant]

The wheel comes from somebody's page on GitHub, so packaging/README.md asks for this before a release
("The llama-cpp-python wheel: where it comes from, and what to check at a release"). It starts in a
checkout of the commit of the release and says its lines like release_checks.py, which is beside it.
"""
from __future__ import annotations

import difflib
import functools
import importlib.metadata
import re
import subprocess
import sys
from pathlib import Path

from release_checks import ROOT, Check, Fault, carry_out, note, run

NAME = "llama-cpp-python"
PLANT = "--plant" in sys.argv[1:]
# Hints for people who build other programs with these libraries. They name folders of the Mac that
# built them, and the app has none of them.
BUILD_HINTS = (".cmake", ".pc")


def files() -> dict[str, Path]:
    """Every file of the wheel that is installed now. uv's notes about the installation, in the
    dist-info folder, are left out."""
    site = next((ROOT / ".venv/lib").glob("python3.*")) / "site-packages"
    wheel = next(found for found in importlib.metadata.distributions(path=[str(site)])
                 if found.metadata["Name"].replace("_", "-") == NAME)
    tops = {file.parts[0] for file in wheel.files if not file.parts[0].endswith(".dist-info")}
    return {str(path.relative_to(site)): path for top in sorted(tops) for path in sorted((site / top).rglob("*"))
            if path.is_file() and "__pycache__" not in path.parts}


def look() -> dict[str, dict[str, object]]:
    """What the wheel that is installed now holds: the text of a text file; of a library its own name
    and those that it asks for inside the wheel, each with its version, and its C functions."""
    texts, libraries = {}, {}
    for name, path in files().items():
        if path.suffix not in (".dylib", ".so"):
            texts[name] = path.read_bytes()
            continue
        links = subprocess.run(["otool", "-L", str(path)], capture_output=True, text=True, check=True).stdout
        symbols = subprocess.run(["nm", "-gUj", str(path)], capture_output=True, text=True, check=True).stdout
        libraries[name] = {"names and versions": re.findall(r"@rpath/.*", links),
                           "C functions": sorted(s for s in symbols.split() if not s.startswith("__Z")),
                           "bytes": path.read_bytes()}
    return {"texts": texts, "libraries": libraries}


@functools.cache
def both() -> tuple[dict, dict]:
    """The prebuilt one and the built one, one after the other in the environment of Sayso."""
    run("uv", "sync", "--locked", "--python", "3.11", "--extra", "whispercpp", "--extra", "smart")
    if PLANT:
        changed = files()["llama_cpp/_utils.py"]
        text = changed.read_text("utf-8")
        changed.unlink()
        changed.write_text(text + "# planted\n", "utf-8")
    prebuilt = look()
    command = re.search(rf"`(CMAKE_ARGS=\S+ uv pip install {NAME}==\S+ --no-binary {NAME})`",
                        (ROOT / "packaging/README.md").read_text("utf-8"))[1]
    # Without the last words uv sees that this version is there already and does nothing.
    said = run("bash", "-c", f"{command} --reinstall-package {NAME}", seconds=3000)
    if said.code:
        raise Fault(f"it could not be built: {said.why()}")
    if PLANT:
        for name, path in files().items():
            if name.startswith("llama_cpp/lib/libggml-metal"):
                path.unlink()
        subprocess.run(["install_name_tool", "-id", "@rpath/libllama.2.dylib",
                        str(files()["llama_cpp/lib/libllama.dylib"])], check=True)
    built = look()
    same = [name for name, library in built["libraries"].items()
            if library["bytes"] == prebuilt["libraries"].get(name, {}).get("bytes")]
    if same:
        raise Fault(f"nothing was built: {same[0]} is still the prebuilt one")
    return prebuilt, built


def the_list() -> str:
    prebuilt, built = both()
    ours, theirs = ({*wheel["texts"], *wheel["libraries"]} for wheel in (built, prebuilt))
    if ours != theirs:
        raise Fault(f"only in the prebuilt one: {', '.join(sorted(theirs - ours)) or 'nothing'}; "
                    f"only in the built one: {', '.join(sorted(ours - theirs)) or 'nothing'}")
    return f"{len(ours)} files, the same in both"


def the_texts() -> str:
    prebuilt, built = both()
    changed = []
    for name, theirs in prebuilt["texts"].items():
        ours = built["texts"].get(name, theirs)
        if ours != theirs:
            print("\n".join(difflib.unified_diff(*(text.decode("utf-8", "replace").splitlines() for text in (theirs, ours)),
                                                 f"prebuilt {name}", f"built {name}", lineterm="", n=0))[:4000])
            changed.append(name)
    faults = [name for name in changed if not name.endswith(BUILD_HINTS)]
    if faults:
        raise Fault(f"these differ: {', '.join(faults)}")
    return f"{len(built['texts']) - len(changed)} files are the same, {len(changed)} hints for builders differ"


def the_libraries() -> str:
    prebuilt, built = both()
    for name, theirs in prebuilt["libraries"].items():
        ours = built["libraries"].get(name, theirs)
        for what in ("names and versions", "C functions"):
            if ours[what] != theirs[what]:
                raise Fault(f"{what} of {name}: built {sorted(set(ours[what]) - set(theirs[what]))}, "
                            f"prebuilt {sorted(set(theirs[what]) - set(ours[what]))}"[:600])
    own = sorted({library["names and versions"][0] for library in built["libraries"].values()})
    note("\n".join(own))
    return f"{len(own)} libraries with the same names, versions and C functions"


def the_self_test() -> str:
    both()
    said = run("uv", "run", "--no-sync", "sayso", "selftest", "--expect-llama")
    line = next((line for line in said.out.splitlines() if line.startswith("selftest llama.cpp")), said.why())
    if said.code:
        raise Fault(line)
    return line


CHECKS = (
    Check("6 llama-cpp-python wheel, list of files", the_list, the_list, "libggml-metal"),
    Check("6 llama-cpp-python wheel, text files", the_texts, the_texts, "llama_cpp/_utils.py"),
    Check("6 llama-cpp-python wheel, libraries", the_libraries, the_libraries, "libllama.2.dylib"),
    Check("6 llama-cpp-python wheel, self test with the built one", the_self_test, the_self_test, "did not import"),
)

if __name__ == "__main__":
    sys.exit(carry_out(CHECKS))
