"""House-style gate: no em-dash (U+2014) outside the one place that handles it.

Exit 1 and list the offending files. Allowed: textnorm.py (the constant) and its test.
"""
from __future__ import annotations

import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
ALLOWED = {
    ROOT / "src" / "sayso" / "textnorm.py",
    ROOT / "tests" / "test_textnorm.py",
}
SCAN = ["src", "tests", "docs", "scripts", "packaging", "README.md", "README.hi.md", "CHANGELOG.md",
        "CODE_OF_CONDUCT.md", "SECURITY.md", "AGENTS.md", "CONTRIBUTING.md", "PRIVACY.md", "NOTICE",
        "THIRD_PARTY_NOTICES.md", "pyproject.toml", ".github"]
EM_DASH = chr(0x2014)
SUFFIXES = {".py", ".md", ".toml", ".txt", ".yml", ".yaml", ".sh"}


def main() -> int:
    bad: list[pathlib.Path] = []
    for entry in SCAN:
        path = ROOT / entry
        files = [path] if path.is_file() else [p for p in path.rglob("*") if p.suffix in SUFFIXES]
        for f in files:
            if f in ALLOWED or ".venv" in f.parts or ".superpowers" in f.parts:
                continue
            try:
                text = f.read_text(encoding="utf-8")
            except (UnicodeDecodeError, OSError):
                continue
            if EM_DASH in text:
                bad.append(f.relative_to(ROOT))
    if bad:
        print("em-dash (U+2014) found in:", file=sys.stderr)
        for f in bad:
            print(f"  {f}", file=sys.stderr)
        return 1
    print("no em-dash outside textnorm")
    return 0


if __name__ == "__main__":
    sys.exit(main())
