"""Build-time check: fail if PyAV or its FFmpeg codecs ended up in Sayso.app.

Usage: python packaging/check_bundle.py dist/Sayso.app

Checks that
  - no file or folder in the bundle belongs to the real PyAV (av.libs, av-*.dist-info,
    compiled av extension modules, or a bundled `av` that is not our stub);
  - no libx264 / libx265 / libav* dylib is present;
  - the stub `av` package is present and is the one that raises the clear error.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

BAD_NAME = re.compile(r"^(libx26[45]|libav[a-z]*|libsw(?:scale|resample)|libpostproc)\b", re.IGNORECASE)
STUB_MARKER = "audio file decoding is not available in the Sayso app"


def problems(app: Path) -> list[str]:
    found: list[str] = []
    if not app.is_dir():
        return [f"{app} is not a directory"]
    stubs = 0
    for path in sorted(app.rglob("*")):
        name = path.name
        if path.is_symlink() and path.is_dir():
            # PyInstaller links Frameworks/<x> to Resources/<x>; judge the real folder once.
            continue
        rel = path.relative_to(app)
        parts = rel.parts
        if BAD_NAME.match(name):
            found.append(f"codec library in bundle: {rel}")
        elif name == "av.libs" or re.match(r"^av-[\d.]+.*\.dist-info$", name):
            found.append(f"real PyAV metadata in bundle: {rel}")
        elif "av" in parts and path.suffix in {".so", ".dylib", ".pyd"}:
            found.append(f"compiled PyAV module in bundle: {rel}")
        elif name == "av" and path.is_dir():
            init = path / "__init__.py"
            others = [p for p in path.iterdir() if p.name != "__init__.py"]
            if init.is_file() and STUB_MARKER in init.read_text(encoding="utf-8") and not others:
                stubs += 1
            else:
                found.append(f"an `av` folder that is not the stub: {rel}")
    if stubs != 1:
        found.append(f"expected exactly one stub av package, found {stubs}")
    return found


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print(__doc__)
        return 2
    bad = problems(Path(argv[1]))
    if bad:
        print("bundle check FAILED:")
        for line in bad:
            print(f"  {line}")
        return 1
    print("bundle check ok: no PyAV, no libx264/libx265/libav*, stub av present")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
