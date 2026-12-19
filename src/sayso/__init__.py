"""Sayso. The version has one source, `pyproject.toml`, read here from the installed metadata."""
from importlib.metadata import PackageNotFoundError, version as _version

try:
    __version__ = _version("syahi-sayso")
except PackageNotFoundError:
    __version__ = "0.0.0+unknown"
