"""Entry point of the bundled Sayso.app.

Double-clicking the app starts the menu bar app (`sayso app`). Any argument is passed to the normal CLI, so
`Sayso.app/Contents/MacOS/Sayso doctor` and `--help` behave like the `sayso` command.
"""
from __future__ import annotations

import multiprocessing
import os
import sys

# Before anything can import onnxruntime: switch off its built-in usage telemetry. The sayso
# package sets this too; it is repeated here so the app never depends on import order.
os.environ["ORT_DISABLE_TELEMETRY"] = "1"
# The same for huggingface_hub's telemetry and its implicit token, leaving a value the person has
# set alone (see sayso/__init__.py).
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")
# Who vouches for the certificate of a server. Python looks for this list where it was built to
# live, and for the Python in this app that is a folder of python.org's installer, which most Macs
# do not have. Without a list every https connection fails, so the speech model could not be
# downloaded. The app brings a list (certifi's); one that the person has named stays.
if not os.environ.get("SSL_CERT_FILE") and not os.environ.get("SSL_CERT_DIR"):
    import certifi

    os.environ["SSL_CERT_FILE"] = certifi.where()
# The app has a PortAudio of its own, with a cure (packaging/portaudio). sounddevice takes any that
# ctypes finds on the Mac, for example an old one in ~/lib or /usr/local/lib, before it looks into
# the app. So here ctypes names the app's.
if hasattr(sys, "_MEIPASS"):
    import ctypes.util

    PORTAUDIO = os.path.join(sys._MEIPASS, "_sounddevice_data/portaudio-binaries/libportaudio.dylib")
    find_library = ctypes.util.find_library
    ctypes.util.find_library = lambda name: PORTAUDIO if name == "portaudio" else find_library(name)

from sayso.cli import main  # noqa: E402


def argv_for_cli(argv: list[str]) -> list[str]:
    # Finder may add -psn_* (old launch serial number) or -NS* flags; they are not ours.
    args = [a for a in argv[1:] if not a.startswith(("-psn_", "-NS"))]
    return args or ["app"]


if __name__ == "__main__":
    multiprocessing.freeze_support()
    sys.exit(main(argv_for_cli(sys.argv)))
