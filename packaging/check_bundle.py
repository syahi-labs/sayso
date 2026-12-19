"""Build-time check: fail if PyAV or FFmpeg codecs ended up in Sayso.app.

Usage: python packaging/check_bundle.py dist/Sayso.app [--require-whispercpp]

It is an allowlist, not a blocklist, so a renamed library cannot slip through:
  - every .dylib in the bundle (hidden `.dylibs` or PyInstaller's `__dot__dylibs` folders
    included) must have an expected name; anything else fails;
  - every Mach-O file is run through `otool -L`; a link to libav*, libx26*, libvpx, libSvtAv1,
    libopus, libmp3lame, libdav1d, libopencore, libwebp or libsharpyuv fails;
  - every Mach-O file is scanned for the byte strings x264, x265 and avcodec_;
  - with --require-whispercpp, libwhisper, the ggml CPU, base and Metal libraries and the
    compiled pywhispercpp module must all be there;
  - no real PyAV files (av.libs, av-*.dist-info, compiled av modules, an `av` folder that is
    not our stub), and exactly one stub `av` package.
"""
from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path
from typing import Callable

# Expected shared libraries, by name with version digits allowed. Add to this list on purpose,
# after checking what the new library is.
ALLOWED_DYLIB = re.compile(
    r"^lib(bz2|crypto|ctranslate2|ffi|lzma|ncursesw|onnxruntime|portaudio|python3\.\d+|readline"
    r"|sqlite3|ssl|tinfow|z"
    # whisper.cpp and ggml (MIT), from the pywhispercpp wheel: the CPU, BLAS (Accelerate) and Metal
    # backends. None of them links a codec library, which the link and byte scans below confirm.
    r"|whisper|ggml(?:-base|-blas|-cpu|-metal)?)(?:\.[\d.]+)?(?:\.dylib)$"
)
# What a bundle that ships whisper.cpp must contain (`--require-whispercpp`), by file name stem.
REQUIRED_WHISPERCPP = ("libwhisper", "libggml-metal", "libggml-cpu", "libggml-base", "_pywhispercpp")
BAD_LINK = re.compile(
    r"(libav\w*|libsw(?:scale|resample)|libpostproc|libx26[45]|libvpx|libSvtAv1\w*|libopus"
    r"|libmp3lame|libdav1d|libopencore\w*|libwebp\w*|libsharpyuv)", re.IGNORECASE)
BAD_BYTES = (b"x264", b"x265", b"avcodec_")
MACHO_MAGIC = {b"\xfe\xed\xfa\xce", b"\xfe\xed\xfa\xcf", b"\xce\xfa\xed\xfe", b"\xcf\xfa\xed\xfe",
               b"\xca\xfe\xba\xbe", b"\xbe\xba\xfe\xca"}
STUB_MARKER = "audio file decoding is not available in the Sayso app"


def is_macho(path: Path) -> bool:
    try:
        with path.open("rb") as f:
            return f.read(4) in MACHO_MAGIC
    except OSError:
        return False


def otool_links(path: Path) -> list[str]:
    out = subprocess.run(["otool", "-L", str(path)], capture_output=True, text=True)
    if out.returncode != 0:
        raise RuntimeError(f"otool failed on {path}: {out.stderr.strip()}")
    return [line.split()[0] for line in out.stdout.splitlines()[1:] if line.strip()]


def problems(app: Path, linked: Callable[[Path], list[str]] = otool_links,
             require_whispercpp: bool = False) -> list[str]:
    found: list[str] = []
    if not app.is_dir():
        return [f"{app} is not a directory"]
    stubs = 0
    for path in sorted(app.rglob("*")):
        if path.is_symlink():
            continue  # PyInstaller links Frameworks/<x> to Resources/<x>; judge the real file once
        rel = path.relative_to(app)
        name = path.name
        if path.is_dir():
            if name == "av.libs" or re.match(r"^av-[\d.]+.*\.dist-info$", name):
                found.append(f"real PyAV metadata in bundle: {rel}")
            elif name == "av":
                init = path / "__init__.py"
                others = [p for p in path.iterdir() if p.name != "__init__.py"]
                if init.is_file() and STUB_MARKER in init.read_text(encoding="utf-8") and not others:
                    stubs += 1
                else:
                    found.append(f"an `av` folder that is not the stub: {rel}")
            continue
        if name.lower().endswith(".dylib") and not ALLOWED_DYLIB.match(name):
            found.append(f"unexpected dylib: {rel}")
        if "av" in rel.parts[:-1] and path.suffix in {".so", ".dylib"}:
            found.append(f"compiled module inside an av folder: {rel}")
        if not is_macho(path):
            continue
        try:
            for lib in linked(path):
                m = BAD_LINK.search(Path(lib).name)
                if m:
                    found.append(f"{rel} links {lib}")
        except RuntimeError as exc:
            found.append(str(exc))
        data = path.read_bytes()
        for needle in BAD_BYTES:
            if needle in data:
                found.append(f"{rel} contains the bytes {needle.decode()!r}")
    if stubs != 1:
        found.append(f"expected exactly one stub av package, found {stubs}")
    if require_whispercpp:
        names = [p.name for p in app.rglob("*") if not p.is_dir()]
        for stem in REQUIRED_WHISPERCPP:
            if not any(n.startswith(stem) for n in names):
                found.append(f"whisper.cpp is missing from the bundle: no {stem}* file")
    return found


def main(argv: list[str]) -> int:
    args = [a for a in argv[1:] if a != "--require-whispercpp"]
    if len(args) != 1:
        print(__doc__)
        return 2
    bad = problems(Path(args[0]), require_whispercpp="--require-whispercpp" in argv[1:])
    if bad:
        print("bundle check FAILED:")
        for line in bad:
            print(f"  {line}")
        return 1
    print("bundle check ok: no PyAV, no unexpected dylib, no codec links or strings, stub av present")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
