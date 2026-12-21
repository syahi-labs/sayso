"""The icon geometry: five states, drawn in code, inside the canvas."""
import math

from sayso.app import icons
from sayso.app.state import ICON_STATES


def test_every_state_has_a_drawing_and_they_all_differ():
    assert set(icons.SHAPES) == set(ICON_STATES)
    drawings = [tuple(map(repr, icons.SHAPES[s])) for s in ICON_STATES]
    assert len(set(drawings)) == len(ICON_STATES) == 5


def test_every_shape_sits_inside_the_18_point_canvas():
    for state, shapes in icons.SHAPES.items():
        for kind, p, _filled in shapes:
            if kind == "rrect":
                x, y, w, h, _r = p
                pts = [(x, y), (x + w, y + h)]
            elif kind == "arc":
                cx, cy, r, a0, a1 = p
                pts = [(cx + r * math.cos(math.radians(a)), cy + r * math.sin(math.radians(a)))
                       for a in (a0, (a0 + a1) / 2, a1)]
            elif kind == "line":
                pts = [(p[0], p[1]), (p[2], p[3])]
            else:
                cx, cy, r = p
                pts = [(cx - r, cy - r), (cx + r, cy + r)]
            for x, y in pts:
                assert -0.5 <= x <= icons.CANVAS + 0.5 and -0.5 <= y <= icons.CANVAS + 0.5, (state, kind)


def test_only_known_shape_kinds_are_used():
    kinds = {k for shapes in icons.SHAPES.values() for k, _, _ in shapes}
    assert kinds <= {"rrect", "arc", "line", "dot"}


def test_the_setup_badge_does_not_touch_the_microphone():
    from sayso.app.state import ICON_SETUP
    badge = [p for kind, p, filled in icons.SHAPES[ICON_SETUP] if kind == "dot"]
    assert len(badge) == 1
    cx, cy, r = badge[0]
    body_x, _y, body_w, _h, _r = icons._BODY[1]
    assert cx - r > body_x + body_w + icons.STROKE / 2   # a clear gap right of the body
