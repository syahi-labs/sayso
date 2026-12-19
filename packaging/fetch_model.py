"""Fetch and verify the pinned ggml model for the offline installer.

    python packaging/fetch_model.py DIR            download into DIR if missing, then hash it
    python packaging/fetch_model.py DIR --verify   only hash what is in DIR

Either way the exit code is 0 only when DIR holds the default model and its full SHA256 equals
the one pinned in `sayso.stt.models` (taken from one commit of the official whisper.cpp
repository). Run by CI before the offline build, and by `build_dmg.sh` right before the model is
copied into the app, so the bundled file is always one that was hashed in this build.
"""
from __future__ import annotations

import sys
from pathlib import Path

from sayso.stt.models import DEFAULT_MODEL, ensure_model, get_model, model_path, verify_model


def main(argv: list[str]) -> int:
    args = [a for a in argv[1:] if a != "--verify"]
    if len(args) != 1:
        print(__doc__)
        return 2
    folder = Path(args[0])
    if "--verify" not in argv[1:]:
        ensure_model(DEFAULT_MODEL, folder)
    model = get_model(DEFAULT_MODEL)
    if not verify_model(DEFAULT_MODEL, folder):
        print(f"{model.filename} in {folder} is missing or fails its SHA256 check", file=sys.stderr)
        return 1
    print(f"{model_path(DEFAULT_MODEL, folder)}: {model.size} bytes, sha256 {model.sha256} ok")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
