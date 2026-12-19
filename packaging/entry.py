"""Entry point of the bundled Sayso.app.

Double-clicking the app starts the menu bar app (`sayso app`). Any argument is passed to the normal CLI, so
`Sayso.app/Contents/MacOS/Sayso doctor` and `--help` behave like the `sayso` command.
"""
from __future__ import annotations

import multiprocessing
import sys

from sayso.cli import main


def argv_for_cli(argv: list[str]) -> list[str]:
    # Finder may add -psn_* (old launch serial number) or -NS* flags; they are not ours.
    args = [a for a in argv[1:] if not a.startswith(("-psn_", "-NS"))]
    return args or ["app"]


if __name__ == "__main__":
    multiprocessing.freeze_support()
    sys.exit(main(argv_for_cli(sys.argv)))
