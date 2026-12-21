"""The menu bar icon as geometry. Five states, one microphone, drawn in code (no image files and
no third-party artwork). `ui.py` draws these shapes into a template image: black on transparent,
so macOS tints it for light and dark menu bars. Coordinates are points on an 18 x 18 canvas with the
origin at the bottom left."""
from __future__ import annotations

from .state import ICON_ERROR, ICON_IDLE, ICON_LISTENING, ICON_SETUP, ICON_STATES, ICON_WORKING

CANVAS = 18.0
STROKE = 1.5

# A shape is (kind, params, filled). Kinds: "rrect" (x, y, w, h, radius), "arc" (cx, cy, r,
# start_degrees, end_degrees), "line" (x1, y1, x2, y2), "dot" (cx, cy, r).
Shape = tuple[str, tuple[float, ...], bool]

_BODY = ("rrect", (6.5, 7.0, 5.0, 8.5, 2.5))
_CRADLE = ("arc", (9.0, 9.5, 4.5, 180.0, 360.0), False)
_STEM = ("line", (9.0, 5.0, 9.0, 3.0), False)
_BASE = ("line", (6.5, 3.0, 11.5, 3.0), False)


def _stand() -> list[Shape]:
    return [_CRADLE, _STEM, _BASE]


SHAPES: dict[str, list[Shape]] = {
    # an outlined microphone: ready and waiting
    ICON_IDLE: [(*_BODY, False)] + _stand(),
    # a solid microphone with sound arcs either side: recording
    ICON_LISTENING: [(*_BODY, True)] + _stand() + [
        ("arc", (9.0, 11.25, 7.5, 155.0, 205.0), False),
        ("arc", (9.0, 11.25, 7.5, -25.0, 25.0), False)],
    # an outlined microphone with three dots inside: transcribing
    ICON_WORKING: [(*_BODY, False)] + _stand() + [
        ("dot", (9.0, 9.0, 0.95), True), ("dot", (9.0, 11.25, 0.95), True),
        ("dot", (9.0, 13.5, 0.95), True)],
    # an outlined microphone with a solid dot at its top right, the way macOS badges an app that
    # wants attention: setup is not finished, so holding the shortcut does nothing yet
    ICON_SETUP: [(*_BODY, False)] + _stand() + [("dot", (14.75, 14.75, 2.0), True)],
    # an outlined microphone struck through: something needs you
    ICON_ERROR: [(*_BODY, False)] + _stand() + [("line", (3.0, 15.5, 15.0, 3.5), False)],
}

assert set(SHAPES) == set(ICON_STATES)
