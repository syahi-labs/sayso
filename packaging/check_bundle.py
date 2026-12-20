"""Build-time check: fail if PyAV or FFmpeg codecs ended up in Sayso.app.

Usage: python packaging/check_bundle.py dist/Sayso.app [--require-whispercpp] [--require-llama]

It is an allowlist, not a blocklist, so a renamed library cannot slip through:
  - every .dylib in the bundle (hidden `.dylibs` or PyInstaller's `__dot__dylibs` folders
    included) must have an expected name; anything else fails;
  - every Mach-O file is run through `otool -L`; a link to libav*, libx26*, libvpx, libSvtAv1,
    libopus, libmp3lame, libdav1d, libopencore, libwebp or libsharpyuv fails;
  - every Mach-O file is scanned for the byte strings x264, x265 and avcodec_;
  - every @rpath, @loader_path and @executable_path link of every Mach-O resolves to a file inside
    the bundle (through that file's own LC_RPATHs and the executable's), and any other link is in
    /usr/lib or /System/Library; a dylib's own install-name ID is not a link;
  - with --require-whispercpp, libwhisper, the ggml CPU, base and Metal libraries and the
    compiled pywhispercpp module must all be there;
  - with --require-llama, llama.cpp (the Smart clean-up tier, from llama-cpp-python) must be there:
    libllama and its own ggml CPU, base and Metal libraries inside a `llama_cpp` folder;
  - no real PyAV files (av.libs, av-*.dist-info, compiled av modules, an `av` folder that is
    not our stub), and exactly one stub `av` package;
  - the licence texts are in Contents/Resources: LICENSE, NOTICE, THIRD_PARTY_NOTICES.md and
    every file of the repository's licenses/ folder, byte for byte;
  - no direct_url.json (it holds the folder a package was installed from), and no file holds the
    builder's home folder path, so a download built on a personal Mac carries no personal name.
    Other people's home paths are expected: third-party wheels keep their own build paths
    (pyobjc, onnxruntime and the Python runtime all do), and they name no one who built Sayso.
"""
from __future__ import annotations

import mmap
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
    r"|whisper|ggml(?:-base|-blas|-cpu|-metal)?"
    # llama.cpp (MIT), from the llama-cpp-python wheel: the Smart clean-up tier. Its own ggml copy
    # sits in llama_cpp/lib and has other version numbers than whisper.cpp's, so the two never
    # share a file name. libmtmd (multimodal) is loaded by the Python wrapper at import.
    r"|llama|mtmd)(?:\.[\d.]+)?(?:\.dylib)$"
)
# What a bundle that ships whisper.cpp must contain (`--require-whispercpp`), by file name stem.
REQUIRED_WHISPERCPP = ("libwhisper", "libggml-metal", "libggml-cpu", "libggml-base", "_pywhispercpp")
# What a bundle that ships llama.cpp must contain (`--require-llama`), inside a llama_cpp folder.
REQUIRED_LLAMA = ("libllama", "libggml-metal", "libggml-cpu", "libggml-base")
BAD_LINK = re.compile(
    r"(libav\w*|libsw(?:scale|resample)|libpostproc|libx26[45]|libvpx|libSvtAv1\w*|libopus"
    r"|libmp3lame|libdav1d|libopencore\w*|libwebp\w*|libsharpyuv)", re.IGNORECASE)
BAD_BYTES = (b"x264", b"x265", b"avcodec_")
MACHO_MAGIC = {b"\xfe\xed\xfa\xce", b"\xfe\xed\xfa\xcf", b"\xce\xfa\xed\xfe", b"\xcf\xfa\xed\xfe",
               b"\xca\xfe\xba\xbe", b"\xbe\xba\xfe\xca"}
STUB_MARKER = "audio file decoding is not available in the Sayso app"
# The licence texts the app must carry, relative to Contents/Resources (see sayso.spec).
REPO = Path(__file__).resolve().parent.parent
NOTICE_FILES = ("LICENSE", "NOTICE", "THIRD_PARTY_NOTICES.md")


def is_macho(path: Path) -> bool:
    try:
        with path.open("rb") as f:
            return f.read(4) in MACHO_MAGIC
    except OSError:
        return False


def _otool(*args: str) -> str:
    out = subprocess.run(["otool", *args], capture_output=True, text=True)
    if out.returncode != 0:
        raise RuntimeError(f"otool failed on {args[-1]}: {out.stderr.strip()}")
    return out.stdout


def otool_links(path: Path) -> list[str]:
    """The libraries `path` links, without its own install-name ID (which `otool -L` lists first
    for a dylib and which is a name, not a dependency)."""
    own = [ln.strip() for ln in _otool("-D", str(path)).splitlines()[1:] if ln.strip()]
    links = [line.split()[0] for line in _otool("-L", str(path)).splitlines()[1:] if line.strip()]
    if own and own[0] in links:
        links.remove(own[0])
    return links


def otool_rpaths(path: Path) -> list[str]:
    """The LC_RPATH entries of `path`."""
    found = []
    lines = _otool("-l", str(path)).splitlines()
    for i, line in enumerate(lines):
        if line.strip() == "cmd LC_RPATH":
            for follow in lines[i + 1:i + 4]:
                m = re.match(r"\s*path (.+) \(offset \d+\)", follow)
                if m:
                    found.append(m.group(1))
                    break
    return found


SYSTEM_PREFIXES = ("/usr/lib/", "/System/Library/")


def unresolved_links(app: Path, path: Path, links: list[str], rpaths: list[str],
                     exe_rpaths: list[str]) -> list[str]:
    """The links of `path` that dyld could not resolve to a file inside `app` (or the system).
    @rpath is tried against the file's own LC_RPATHs and the executable's; @loader_path is the
    folder of the file and @executable_path is Contents/MacOS."""
    exe_dir = app / "Contents" / "MacOS"
    root = app.resolve()

    def inside(candidate: Path) -> bool:
        try:
            return candidate.exists() and candidate.resolve().is_relative_to(root)
        except OSError:
            return False

    def expand(rp: str) -> Path | None:
        if rp.startswith("@loader_path"):
            return path.parent / rp[len("@loader_path"):].lstrip("/")
        if rp.startswith("@executable_path"):
            return exe_dir / rp[len("@executable_path"):].lstrip("/")
        return Path(rp) if rp.startswith("/") else None

    bad = []
    for lib in links:
        if lib.startswith(SYSTEM_PREFIXES):
            continue
        if lib.startswith("@loader_path/"):
            ok = inside(path.parent / lib[len("@loader_path/"):])
        elif lib.startswith("@executable_path/"):
            ok = inside(exe_dir / lib[len("@executable_path/"):])
        elif lib.startswith("@rpath/"):
            rest = lib[len("@rpath/"):]
            ok = any((base := expand(rp)) is not None and inside(base / rest)
                     for rp in [*rpaths, *exe_rpaths])
        else:
            ok = False
        if not ok:
            bad.append(lib)
    return bad


def notice_problems(app: Path, repo: Path = REPO) -> list[str]:
    """The licence texts that are missing from the app or differ from the repository's."""
    resources = app / "Contents" / "Resources"
    wanted = [(name, repo / name) for name in NOTICE_FILES]
    licenses = repo / "licenses"
    texts = sorted(p for p in licenses.iterdir() if p.is_file()) if licenses.is_dir() else []
    if not texts:
        return [f"the repository has no licence texts in {licenses}"]
    wanted += [(f"licenses/{p.name}", p) for p in texts]
    found = []
    for rel, source in wanted:
        shipped = resources / rel
        if not shipped.is_file():
            found.append(f"licence text missing from the bundle: Contents/Resources/{rel}")
        elif source.is_file() and shipped.read_bytes() != source.read_bytes():
            found.append(f"licence text differs from the repository: Contents/Resources/{rel}")
    return found


def holds(path: Path, needle: str) -> bool:
    """Whether the bytes of `path` contain `needle`. Read through mmap, so a large model file
    costs no memory."""
    if not needle:
        return False
    try:
        with path.open("rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as data:
            return data.find(needle.encode()) != -1
    except ValueError:  # an empty file cannot be mapped
        return False


def builder_home() -> str:
    """The builder's home folder, as the build would have written it; empty when it is too short
    to search for (a home of `/` would match everything)."""
    home = str(Path.home())
    return home if home.count("/") >= 2 else ""


def problems(app: Path, linked: Callable[[Path], list[str]] = otool_links,
             require_whispercpp: bool = False, require_llama: bool = False,
             rpaths_of: Callable[[Path], list[str]] = otool_rpaths,
             home: str | None = None, repo: Path = REPO) -> list[str]:
    found: list[str] = []
    if not app.is_dir():
        return [f"{app} is not a directory"]
    home = builder_home() if home is None else home
    found += notice_problems(app, repo)
    stubs = 0
    exe_rpaths: list[str] = []
    for exe in sorted((app / "Contents" / "MacOS").glob("*")):
        if exe.is_file() and is_macho(exe):
            try:
                exe_rpaths += rpaths_of(exe)
            except RuntimeError as exc:
                found.append(str(exc))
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
        if name == "direct_url.json":
            found.append(f"install-source record in bundle (holds the build folder): {rel}")
        if holds(path, home):
            found.append(f"{rel} contains the builder's home folder path")
        if name.lower().endswith(".dylib") and not ALLOWED_DYLIB.match(name):
            found.append(f"unexpected dylib: {rel}")
        if "av" in rel.parts[:-1] and path.suffix in {".so", ".dylib"}:
            found.append(f"compiled module inside an av folder: {rel}")
        if not is_macho(path):
            continue
        try:
            links = linked(path)
            for lib in links:
                m = BAD_LINK.search(Path(lib).name)
                if m:
                    found.append(f"{rel} links {lib}")
            if any(not lib.startswith(SYSTEM_PREFIXES) for lib in links):
                for lib in unresolved_links(app, path, links, rpaths_of(path), exe_rpaths):
                    found.append(f"{rel} links {lib}, which does not resolve inside the bundle")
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
    if require_llama:
        inside = [p.name for p in app.rglob("*") if not p.is_dir() and "llama_cpp" in p.parts]
        for stem in REQUIRED_LLAMA:
            if not any(n.startswith(stem) for n in inside):
                found.append(f"llama.cpp is missing from the bundle: no llama_cpp/**/{stem}* file")
    return found


def main(argv: list[str]) -> int:
    flags = ("--require-whispercpp", "--require-llama")
    args = [a for a in argv[1:] if a not in flags]
    if len(args) != 1:
        print(__doc__)
        return 2
    bad = problems(Path(args[0]), require_whispercpp="--require-whispercpp" in argv[1:],
                   require_llama="--require-llama" in argv[1:])
    if bad:
        print("bundle check FAILED:")
        for line in bad:
            print(f"  {line}")
        return 1
    print("bundle check ok: no PyAV, no unexpected dylib, no codec links or strings, stub av present, "
          "licence texts present, no build path")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
