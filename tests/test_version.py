import tomllib
from pathlib import Path

from sayso import __version__


# Needs the package installed (uv sync): __version__ comes from the installed metadata.
def test_version_matches_pyproject():
    root = Path(__file__).resolve().parent.parent
    declared = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))["project"]["version"]
    assert __version__ == declared
