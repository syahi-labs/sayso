"""A trial for GitHub's Macs: how llama-cpp-python built from its source archive differs from the
prebuilt wheel that Sayso ships. It only looks and never fails."""
from __future__ import annotations

import importlib.metadata
import os
import re
import subprocess
import time
import traceback
from pathlib import Path

ROOT = Path.cwd()
NAME = "llama-cpp-python"
VERSION = re.search(r'"llama-cpp-python==([\d.]+)', (ROOT / "pyproject.toml").read_text("utf-8"))[1]
COMMAND = ["uv", "pip", "install", f"{NAME}=={VERSION}", "--no-binary", NAME]   # packaging/README.md
BUILD = {**os.environ, "CMAKE_ARGS": "-DGGML_METAL=on"}
T0 = time.monotonic()


def title(text):
    print(f"::endgroup::\n::group::{time.monotonic() - T0:6.1f} s  {text}", flush=True)


def run(*command, seconds=2400, show=4000, **more):
    began = time.monotonic()
    print("$", " ".join(map(str, command))[:700], flush=True)
    done = subprocess.run([str(c) for c in command], capture_output=True, text=True, timeout=seconds, **more)
    print(done.stdout[-show:], done.stderr[-show:], sep="\n--- stderr\n" if done.stderr else "")
    print(f"   exit {done.returncode} after {time.monotonic() - began:.1f} s", flush=True)
    return done


def package(venv):
    site = next((ROOT / venv / "lib").glob("python3.*")) / "site-packages"
    found = next(d for d in importlib.metadata.distributions(path=[str(site)]) if d.metadata["Name"].replace("_", "-") == NAME)
    return site, sorted(str(f) for f in found.files if "__pycache__" not in str(f))


def libraries(venv):
    site, files = package(venv)
    facts = {}
    for name in files:
        if name.endswith((".dylib", ".so")):
            path = site / name
            load = subprocess.run(["otool", "-l", str(path)], capture_output=True, text=True).stdout
            links = subprocess.run(["otool", "-L", str(path)], capture_output=True, text=True).stdout.splitlines()[1:]
            symbols = subprocess.run(["nm", "-gUj", str(path)], capture_output=True, text=True).stdout.split()
            facts[name] = {"size": path.stat().st_size, "minos": re.findall(r"minos (\S+)", load), "sdk": re.findall(r"sdk (\S+)", load),
                           "arch": subprocess.run(["lipo", "-archs", str(path)], capture_output=True, text=True).stdout.strip(),
                           "links": [" ".join(line.split()) for line in links],
                           "c": sorted(s for s in symbols if not s.startswith("__Z")), "all": len(symbols)}
    return facts


ASK = """
import ctypes, sys, pathlib
import llama_cpp
lib = pathlib.Path(llama_cpp.__file__).parent / "lib"
print("version", llama_cpp.__version__, "offload", llama_cpp.llama_supports_gpu_offload())
print("system", llama_cpp.llama_print_system_info().decode())
for name in ("ggml_version", "ggml_commit"):
    for file in sorted(lib.glob("libggml-base*.dylib")):
        try:
            f = getattr(ctypes.CDLL(str(file)), name); f.restype = ctypes.c_char_p; print(file.name, name, f())
        except Exception as e: print(file.name, name, e)
"""


def prebuilt():
    title("the prebuilt wheel, as uv.lock pins it")
    run("uv", "sync", "--locked", "--python", "3.11", "--extra", "whispercpp", "--extra", "smart", show=1500)
    title("the command of packaging/README.md, word for word, beside the prebuilt wheel")
    before = package(".venv")[1]
    run(*COMMAND, env=BUILD)
    print("the same files as before:", package(".venv")[1] == before, flush=True)


def built():
    title("the same command in an environment of its own")
    run("uv", "venv", "--python", "3.11", "built")
    run(*COMMAND, "--python", "built/bin/python", "-v", env=BUILD, show=6000)


def compare():
    title("the files")
    ours, theirs = package("built")[1], package(".venv")[1]
    print(len(theirs), "prebuilt,", len(ours), "built")
    print("only in the prebuilt:", sorted(set(theirs) - set(ours)))
    print("only in the built:", sorted(set(ours) - set(theirs)))
    print("\n".join(theirs[:400]))
    title("the libraries")
    one, two = libraries(".venv"), libraries("built")
    for name in sorted(set(one) | set(two)):
        for label, facts in (("prebuilt", one.get(name)), ("built", two.get(name))):
            if facts:
                print(name, label, {k: v for k, v in facts.items() if k != "c"}, "C functions", len(facts["c"]))
        if name in one and name in two:
            a, b = set(one[name]["c"]), set(two[name]["c"])
            print("   C functions only in the prebuilt:", sorted(a - b)[:40], "only in the built:", sorted(b - a)[:40])
    title("what each says about itself")
    for venv in (".venv", "built"):
        run(ROOT / venv / "bin/python", "-c", ASK, show=3000)
    for venv in (".venv", "built"):
        site = package(venv)[0]
        run("cat", next(site.glob("llama_cpp_python-*.dist-info")) / "WHEEL")


def selftest():
    title("the self test of Sayso with the built one")
    run(*COMMAND, "--reinstall-package", NAME, env=BUILD, show=1500)
    ours = libraries("built")
    now = libraries(".venv")
    print("the environment of Sayso now holds the built one:", {k: v["size"] for k, v in ours.items()} == {k: v["size"] for k, v in now.items()})
    run("uv", "run", "--no-sync", "sayso", "selftest", "--expect-llama", env={**os.environ, "HOME": str(ROOT / "emptyhome")})


for part in (prebuilt, built, compare, selftest):
    try:
        part()
    except Exception:  # noqa: BLE001 - the next part may still show something
        traceback.print_exc()
print("::endgroup::")
