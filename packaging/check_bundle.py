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
  - no Mach-O file was built for a newer macOS than the oldest one Info.plist lets the app open on
    (LSMinimumSystemVersion): on that older macOS the file may fail to load;
  - with --require-whispercpp, libwhisper, the ggml CPU, base and Metal libraries and the
    compiled pywhispercpp module must all be there;
  - with --require-llama, llama.cpp (the Smart clean-up tier, from llama-cpp-python) must be there:
    libllama and its own ggml CPU, base and Metal libraries inside a `llama_cpp` folder;
  - no real PyAV files (av.libs, av-*.dist-info, compiled av modules, an `av` folder that is
    not our stub), and exactly one stub `av` package;
  - no Windows library or program, by its name or by how every one of them begins, inside a zip
    too: they are of no use on a Mac, and PortAudio's hold an SDK with a licence of its own;
  - PortAudio is there, and each copy of it is the one that packaging/portaudio builds, with its
    makers' cure for a stop that can hang for good: its version text and its code both show it;
  - the app icon is Contents/Resources/Sayso.icns, byte for byte the repository's
    packaging/Sayso.icns, and Info.plist names it as CFBundleIconFile;
  - the licence texts are in Contents/Resources: LICENSE, NOTICE, THIRD_PARTY_NOTICES.md and
    every file of the repository's licenses/ folder, byte for byte;
  - no direct_url.json (it holds the folder a package was installed from), and no file holds a
    build path: the checkout's own path (plain or percent-encoded, as in a file:// URL), and, on a
    build outside GitHub Actions, the builder's home folder (both `Path.home()` and the account's
    home from the password database, so a temp HOME cannot hide it). Files packed inside
    PyInstaller's archives (the executable's CArchive, its PYZ of compiled modules, and any .zip
    such as base_library.zip) are decompressed and scanned too, so a personal name cannot ship in
    a public download. Other people's home paths are expected: third-party wheels keep their own
    build paths (pyobjc, onnxruntime, tokenizers and the Python runtime all do, and on a GitHub
    runner they are /Users/runner/... like the runner's own home), and they name no one who built
    Sayso. Reading the archives needs PyInstaller (the `build` dependency group).

When all is well it also prints the names of the shared libraries in the app, so the log of a build
can be held against THIRD_PARTY_NOTICES.md.
"""
from __future__ import annotations

import io
import mmap
import os
import plistlib
import pwd
import re
import subprocess
import sys
import urllib.parse
import xml.parsers.expat
import zipfile
from pathlib import Path
from typing import Callable, Iterator, Mapping

# Expected shared libraries: the name without "lib" and the version, and words of its notice in
# THIRD_PARTY_NOTICES.md (a test looks them up). Add to this list on purpose, after checking what
# the new library is and what its licence asks for. GNU readline (GPL-3.0) is left out on purpose,
# and so is ncurses, which only came with it.
LIBRARIES = {
    r"python3\.\d+": "its own Python (CPython", "crypto": "| OpenSSL 3.0", "ssl": "| OpenSSL 3.0",
    "sqlite3": "| SQLite 3", "lzma": "| XZ Utils 5.2", "bz2": "bzip2 (bzip2 licence",
    "z": "zlib (Zlib", "ffi": "libffi (MIT",
    "ctranslate2": "| ctranslate2 |", "onnxruntime": "| onnxruntime |",
    "portaudio": "PortAudio by Ross Bencina",
    # From the pywhispercpp wheel: the CPU, BLAS (Accelerate) and Metal backends. None of them
    # links a codec library, which the link and byte scans below confirm.
    "whisper": "### whisper.cpp and ggml",
    "ggml(?:-base|-blas|-cpu|-metal)?": "### whisper.cpp and ggml",
    # From the llama-cpp-python wheel: the Smart clean-up tier. Its own ggml copy sits in
    # llama_cpp/lib and has other version numbers than whisper.cpp's, so the two never share a
    # file name. libmtmd (multimodal) is loaded by the Python wrapper at import.
    "llama": "### llama.cpp and ggml", "mtmd": "### llama.cpp and ggml",
}
ALLOWED_DYLIB = re.compile(r"^lib(" + "|".join(LIBRARIES) + r")(?:\.[\d.]+)?(?:\.dylib)$")
WINDOWS_SUFFIXES = {".dll", ".exe", ".pyd"}
WINDOWS_MAGIC = b"MZ"
# What a bundle that ships whisper.cpp must contain (`--require-whispercpp`), by file name stem.
REQUIRED_WHISPERCPP = ("libwhisper", "libggml-metal", "libggml-cpu", "libggml-base", "_pywhispercpp")
# What a bundle that ships llama.cpp must contain (`--require-llama`), inside a llama_cpp folder.
REQUIRED_LLAMA = ("libllama", "libggml-metal", "libggml-cpu", "libggml-base")
# What the app's PortAudio must hold (packaging/portaudio): the version text it is built with, and the
# name of a queue that only the cure for a stop that hangs brings into it.
PORTAUDIO_CURED = (b"revision 147dd72+sayso.1175", b"PortAudio.CoreAudio.startStop")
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
# The app icon (made by make_icon.py), relative to the repository and to Contents/Resources.
ICON_SOURCE = "packaging/Sayso.icns"
ICON_NAME = "Sayso.icns"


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


def otool_minimum_macos(path: Path) -> list[str]:
    """The oldest macOS that `path` was built for: `minos` of LC_BUILD_VERSION, or `version` of the
    older LC_VERSION_MIN_MACOSX. A universal file can give more than one version; the files in the
    app are all arm64 only."""
    found, command = [], ""
    for line in _otool("-l", str(path)).splitlines():
        words = line.split()
        if len(words) != 2:
            continue
        if words[0] == "cmd":
            command = words[1]
        elif (command, words[0]) in {("LC_BUILD_VERSION", "minos"),
                                     ("LC_VERSION_MIN_MACOSX", "version")}:
            found.append(words[1])
    return found


def version_key(version: str) -> tuple[int, ...]:
    """"14.0" as (14,), so that "14" and "14.0" are the same version."""
    parts = [int(n) for n in version.split(".")]
    while parts and parts[-1] == 0:
        parts.pop()
    return tuple(parts)


def declared_minimum(app: Path) -> str | None:
    """LSMinimumSystemVersion of the app: "" when Info.plist names none (or something that is not a
    version number), None when Info.plist cannot be read, which `icon_problems` reports."""
    try:
        info = plistlib.loads((app / "Contents" / "Info.plist").read_bytes())
    except (OSError, ValueError, AttributeError, xml.parsers.expat.ExpatError):
        return None
    if not isinstance(info, dict):
        return None
    version = info.get("LSMinimumSystemVersion")
    return version if isinstance(version, str) and re.fullmatch(r"\d+(\.\d+)*", version) else ""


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
    found = [f"licence text missing from the repository: {name}"
             for name in NOTICE_FILES if not (repo / name).is_file()]
    wanted = [(name, repo / name) for name in NOTICE_FILES if (repo / name).is_file()]
    licenses = repo / "licenses"
    texts = sorted(p for p in licenses.rglob("*") if p.is_file()) if licenses.is_dir() else []
    if not texts:
        found.append(f"the repository has no licence texts in {licenses}")
    wanted += [(f"licenses/{p.relative_to(licenses).as_posix()}", p) for p in texts]
    for rel, source in wanted:
        shipped = resources / rel
        if not shipped.is_file():
            found.append(f"licence text missing from the bundle: Contents/Resources/{rel}")
        elif shipped.read_bytes() != source.read_bytes():
            found.append(f"licence text differs from the repository: Contents/Resources/{rel}")
    return found


def icon_problems(app: Path, repo: Path = REPO) -> list[str]:
    """The app icon is missing, differs from the repository's, or is not the one Info.plist names."""
    found: list[str] = []
    source = repo / ICON_SOURCE
    shipped = app / "Contents" / "Resources" / ICON_NAME
    if not source.is_file():
        found.append(f"app icon missing from the repository: {ICON_SOURCE}")
    if not shipped.is_file():
        found.append(f"app icon missing from the bundle: Contents/Resources/{ICON_NAME}")
    elif source.is_file() and shipped.read_bytes() != source.read_bytes():
        found.append(f"app icon differs from the repository: Contents/Resources/{ICON_NAME}")
    plist = app / "Contents" / "Info.plist"
    try:
        info = plistlib.loads(plist.read_bytes())
    except (OSError, ValueError, AttributeError, xml.parsers.expat.ExpatError) as exc:
        # plistlib.InvalidFileException is a ValueError; truncated XML raises ExpatError, and a
        # malformed <date> makes plistlib itself raise AttributeError
        found.append(f"cannot read Contents/Info.plist: {exc}")
        return found
    if not isinstance(info, dict):
        found.append(f"Contents/Info.plist is a {type(info).__name__}, not a dictionary")
        return found
    icon_file = info.get("CFBundleIconFile")
    if icon_file not in (ICON_NAME, ICON_NAME.removesuffix(".icns")):
        found.append(f"Info.plist CFBundleIconFile is {icon_file!r}, not {ICON_NAME!r}")
    return found


def portaudio_problems(app: Path) -> list[str]:
    """The app has no PortAudio, or one whose stop can hang."""
    copies = sorted(p for p in app.rglob("libportaudio*.dylib") if not p.is_symlink())
    if not copies:
        return ["PortAudio is missing from the bundle"]
    return [f"PortAudio lacks the cure for a stop that hangs (packaging/portaudio): {p.relative_to(app)}"
            for p in copies if not all(words in p.read_bytes() for words in PORTAUDIO_CURED)]


def account_home() -> str:
    """The home folder of the account running the check, from the password database: a temp
    HOME (as the tests and some build scripts set) does not hide it."""
    try:
        return pwd.getpwuid(os.getuid()).pw_dir
    except (KeyError, OSError):
        return ""


def build_paths(repo: Path = REPO, env: Mapping[str, str] | None = None,
                homes: list[str] | None = None) -> dict[bytes, str]:
    """The byte strings no bundled file may hold, each with a label for the report.

    The checkout path is always searched for, plain and percent-encoded (a file:// URL), with no
    trailing slash so the folder itself counts. The
    builder's home is searched for only outside GitHub Actions: there it is /Users/runner, which
    third-party wheels built on GitHub runners carry in their own build paths. A home is matched
    with its trailing slash, so /Users/ann does not match /Users/anna, and a home too short to
    mean anything (`/`) is skipped."""
    env = os.environ if env is None else env
    found: dict[bytes, str] = {}
    checkout = str(repo).rstrip("/")
    for form in (checkout, urllib.parse.quote(checkout)):
        found.setdefault(form.encode(), "the checkout path")
    if env.get("GITHUB_ACTIONS") != "true":
        for home in (homes if homes is not None else [str(Path.home()), account_home()]):
            home = home.rstrip("/")
            if home.count("/") >= 2:
                for form in (home, urllib.parse.quote(home)):
                    found.setdefault((form + "/").encode(), "the builder's home folder path")
    return found


# The markers of the two PyInstaller archive formats: the cookie at the end of a CArchive (the
# one inside the app's executable) and the first bytes of a PYZ. A file with neither is never
# handed to PyInstaller's readers, so PyInstaller is needed only when there is an archive to read.
CARCHIVE_COOKIE = b"MEI\014\013\012\013\016"
PYZ_MAGIC = b"PYZ\0"
# The file names that can be an archive, besides the executables in Contents/MacOS.
ARCHIVE_SUFFIXES = frozenset({".pkg", ".pyz", ".zip"})


def archive_kind(path: Path) -> str:
    """"zip", "carchive", "pyz" or "" for a file that is none of them, from the file's own
    bytes."""
    if path.suffix in ARCHIVE_SUFFIXES and zipfile.is_zipfile(path):
        return "zip"
    try:
        with path.open("rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as data:
            if data.rfind(CARCHIVE_COOKIE) != -1:
                return "carchive"
            if data[:len(PYZ_MAGIC)] == PYZ_MAGIC:
                return "pyz"
    except ValueError:  # an empty file cannot be mapped
        pass
    return ""


def archive_members(path: Path) -> Iterator[tuple[str, bytes]]:
    """The decompressed members of a PyInstaller archive or a zip file at `path`, by name. A
    file that is neither yields nothing (and needs no PyInstaller). The CArchive appended to the
    app's executable holds the PYZ of compiled modules, whose entries are opened as well."""
    kind = archive_kind(path)
    if kind == "zip":
        yield from _zip_members(path.read_bytes(), path.name)
        return
    if not kind:
        return
    from PyInstaller.archive.readers import (PKG_ITEM_PYZ, PKG_ITEM_ZIPFILE, CArchiveReader,
                                             ZlibArchiveReader)
    if kind == "pyz":
        yield from _pyz_members(ZlibArchiveReader(str(path)), path.name)
        return
    reader = CArchiveReader(str(path))
    for name, entry in reader.toc.items():
        typecode = entry[-1]
        if typecode == PKG_ITEM_PYZ:
            yield from _pyz_members(reader.open_embedded_archive(name), f"{path.name}:{name}")
        elif typecode == PKG_ITEM_ZIPFILE:
            yield from _zip_members(reader.extract(name), f"{path.name}:{name}")
        else:
            yield f"{path.name}:{name}", reader.extract(name)


def _pyz_members(pyz, label: str) -> Iterator[tuple[str, bytes]]:
    for name in pyz.toc:
        data = pyz.extract(name, raw=True)
        if data:
            yield f"{label}:{name}", data


def _zip_members(data: bytes, label: str) -> Iterator[tuple[str, bytes]]:
    with zipfile.ZipFile(io.BytesIO(data)) as zf:
        for info in zf.infolist():
            if not info.is_dir():
                yield f"{label}:{info.filename}", zf.read(info)


def is_archive_candidate(app: Path, path: Path) -> bool:
    """Files that can hold a PyInstaller archive or a zip: the executables in Contents/MacOS,
    and any .pkg, .pyz or .zip."""
    return path.parent == app / "Contents" / "MacOS" or path.suffix in ARCHIVE_SUFFIXES


def path_hits(data, needles: Mapping[bytes, str]) -> list[str]:
    """The labels of the needles found in `data` (bytes or an mmap), once each."""
    return sorted({label for needle, label in needles.items() if data.find(needle) != -1})


def file_hits(path: Path, needles: Mapping[bytes, str]) -> list[str]:
    """`path_hits` over the raw bytes of `path`, read through mmap so a large model file costs
    no memory."""
    try:
        with path.open("rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as data:
            return path_hits(data, needles)
    except ValueError:  # an empty file cannot be mapped
        return []


def is_windows_file(path: Path) -> bool:
    """A Windows library or program: by its name, or by the "MZ" at the start of every one."""
    if path.suffix.lower() in WINDOWS_SUFFIXES:
        return True
    with path.open("rb") as file:
        return file.read(2) == WINDOWS_MAGIC


def shared_libraries(app: Path) -> list[str]:
    """The names of the shared libraries in the app, each once. Left out: compiled Python modules
    (.so), which belong to the packages in THIRD_PARTY_NOTICES.md, and the program itself."""
    program = app / "Contents" / "MacOS"
    return sorted({p.name for p in app.rglob("*") if p.is_file() and not p.is_symlink()
                   and p.suffix != ".so" and p.parent != program and is_macho(p)})


def problems(app: Path, linked: Callable[[Path], list[str]] = otool_links,
             require_whispercpp: bool = False, require_llama: bool = False,
             rpaths_of: Callable[[Path], list[str]] = otool_rpaths,
             needles: Mapping[bytes, str] | None = None, repo: Path = REPO,
             expect_archive: bool = True,
             minimum_of: Callable[[Path], list[str]] = otool_minimum_macos) -> list[str]:
    """Everything wrong with `app`. `expect_archive=False` is for the tests' fake apps, whose
    executables are stand-ins: a real Sayso.app's executable must carry PyInstaller's archive,
    or its packed files would go unscanned."""
    found: list[str] = []
    if not app.is_dir():
        return [f"{app} is not a directory"]
    needles = build_paths(repo) if needles is None else needles
    found += notice_problems(app, repo)
    found += icon_problems(app, repo)
    found += portaudio_problems(app)
    oldest = declared_minimum(app)
    if oldest == "":
        found.append("Info.plist names no LSMinimumSystemVersion")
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
        for label in file_hits(path, needles):
            found.append(f"{rel} contains {label}")
        if is_archive_candidate(app, path):
            try:
                members = 0
                for member, data in archive_members(path):
                    members += 1
                    for label in path_hits(data, needles):
                        found.append(f"{rel} (packed {member}) contains {label}")
                    if (Path(member).suffix.lower() in WINDOWS_SUFFIXES
                            or bytes(data[:2]) == WINDOWS_MAGIC):
                        found.append(f"Windows file in bundle: {rel} (packed {member})")
                if (expect_archive and not members and path.parent == app / "Contents" / "MacOS"
                        and is_macho(path)):
                    found.append(f"found no PyInstaller archive in {rel}: packed files not scanned")
            except ImportError:
                found.append(f"cannot read the archives in {rel}: PyInstaller is not installed "
                             f"(run with `uv run --group build`)")
            except Exception as exc:  # a damaged archive must fail the check, not pass it
                found.append(f"cannot read the archive {rel}: {exc}")
        if name.lower().endswith(".dylib") and not ALLOWED_DYLIB.match(name):
            found.append(f"unexpected dylib: {rel}")
        if is_windows_file(path):
            found.append(f"Windows file in bundle: {rel}")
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
            newer = [v for v in minimum_of(path) if oldest and version_key(v) > version_key(oldest)]
            if newer:
                found.append(f"{rel} is built for macOS {newer[0]} or later, but the app says "
                             f"{oldest} (LSMinimumSystemVersion)")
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
    print("bundle check ok: no PyAV, no unexpected dylib, no Windows file, no codec links or strings, "
          "stub av present, PortAudio with its cure, app icon and licence texts present, no build "
          "path, no file built for a newer macOS")
    print("shared libraries in the app: " + ", ".join(shared_libraries(Path(args[0]))))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
