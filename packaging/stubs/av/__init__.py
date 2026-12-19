"""Stand-in for PyAV inside the Sayso app.

faster-whisper imports `av` at module level (in `faster_whisper.audio`), but Sayso hands
it numpy arrays and never asks it to decode a file. Shipping the real PyAV would add about
41 MB and GPL-built FFmpeg code for a feature we do not use. This module satisfies the
import and fails with a clear message if anything ever tries to use it.
"""

__version__ = "0.0.0+sayso-stub"

_MESSAGE = "audio file decoding is not available in the Sayso app"


class AVUnavailable(AttributeError, RuntimeError):
    """Both kinds on purpose: callers that guard with hasattr or getattr(av, name, default)
    see an ordinary missing attribute, and callers that actually use PyAV get a RuntimeError."""


def __getattr__(name: str):
    # Python looks up dunder names (__path__, __wrapped__, ...) on modules during import
    # and inspection. Those stay plain AttributeErrors.
    if name.startswith("__") and name.endswith("__"):
        raise AttributeError(name)
    raise AVUnavailable(f"{_MESSAGE} (av.{name})")
