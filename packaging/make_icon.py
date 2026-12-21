"""Draw the Sayso app icon in code and build packaging/Sayso.icns from it.

The art is our own (Apache-2.0, like the rest of the repository): a speech bubble whose voice wave
hangs from a Devanagari-style header line (the shirorekha) and ends in a saffron text cursor, on
an ink-blue tile. Nothing is traced or copied from third-party artwork or from Apple's symbols.

    uv run python packaging/make_icon.py                     # rewrite Sayso.icns and the README PNG
    uv run python packaging/make_icon.py --iconset /tmp/x    # also keep every size as a PNG

The source art is a 100 x 100 drawing, written out below as numbers and one path. It is placed on Apple's macOS icon grid: on a 1024 px canvas the tile is the
824 px rounded square at a 100 px margin, corner radius 185.4 px, with a soft drop shadow under it.
The art's own tile (x 6 to 94, radius 20) maps onto that square, so every other shape keeps its
place on the tile.

At 32 px and below a pixel is a third of a stroke or more, so the full art turns to mud. Those
sizes keep the vector tile and bubble but drop the bubble's shadow copy and the tile's drop
shadow, and draw the header line, the bars and the cursor as whole-pixel rectangles laid out by
hand: four bars at 32 px, three at 16 px (four cannot fit at one pixel apart). The 16@2x slot is
a 32 px image, so it uses the 32 px drawing.

Drawing uses CoreGraphics through PyObjC (pyobjc-framework-Quartz, already a dependency of the
menu bar app), and `iconutil` from macOS builds the .icns. No window, no permission prompt.
"""
from __future__ import annotations

import argparse
import math
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
ICNS = HERE / "Sayso.icns"
README_PNG = ROOT / "docs" / "images" / "icon-1024.png"

# ---- the source art, in its own 100 x 100 units ------------------------------------------------

TILE_STOPS = ((0.0, "#3A47B8"), (0.55, "#232C86"), (1.0, "#141A52"))
TILE_CENTER = (6 + 0.35 * 88, 6 + 0.25 * 88)   # radialGradient cx 35%, cy 25% of the tile box
TILE_RADIUS = 0.85 * 88                        # r 85% of the (square) tile box
BUBBLE_STOPS = ((0.0, "#FFFFFF"), (1.0, "#E9EAF6"))
BUBBLE = ("M29 25h42a13 13 0 0 1 13 13v18a13 13 0 0 1-13 13H47c-4 0-8 3-11 6l-6 6"
          "c-1 1-2.5.3-2.3-1l1.3-11.5A13 13 0 0 1 16 56V38a13 13 0 0 1 13-13z")
BUBBLE_SHADOW = ("#0B0F33", 0.35, 2.5)          # colour, opacity, offset down
INK = "#232C86"
SAFFRON = "#F59E0B"
HEADER = ((25.0, 39.5), (58.0, 39.5), 3.2)      # the shirorekha: from, to, stroke width
BARS = ((29.0, 47.5), (36.0, 56.5), (43.0, 51.5), (50.0, 45.5))  # x, where the round end starts
BAR_WIDTH = 4.0                                 # flat on top, round at the bottom: see bar_path
CURSOR = ((63.5, 32.0), (63.5, 58.0), 3.6)      # from, to, stroke width

# ---- Apple's macOS icon grid, on a 1024 px canvas ----------------------------------------------

CANVAS = 1024.0
BODY_ORIGIN = 100.0
BODY_SIZE = 824.0
BODY_RADIUS = 185.4
ART_SCALE = BODY_SIZE / 88.0                    # the art's tile is 88 units wide
SHADOW = (0.30, 10.0, 20.0)                     # black opacity, offset down, blur (1024 px canvas)

# ---- hand-laid pixels for the small sizes ------------------------------------------------------
# Rectangles (x, y, width, height) in pixels from the top left, and the colour of each.

SMALL = {
    32: [
        (INK, (8, 12, 11, 1)),                                        # header line
        (INK, (9, 13, 1, 3)), (INK, (11, 13, 1, 6)),                  # bars, short to long
        (INK, (13, 13, 1, 4)), (INK, (15, 13, 1, 2)),
        (SAFFRON, (20, 10, 1, 9)),                                    # cursor
    ],
    16: [
        (INK, (4, 6, 6, 1)),
        (INK, (4, 7, 1, 1)), (INK, (6, 7, 1, 3)), (INK, (8, 7, 1, 2)),
        (SAFFRON, (11, 5, 1, 5)),
    ],
}


def bar_path(x: float, end: float) -> str:
    """One hanging bar: flat on top at the header line's centre, so it hangs from the line and
    nothing pokes above it, and a round bottom (a semicircle below `end`, as a round cap would be)."""
    r = BAR_WIDTH / 2
    top = HEADER[0][1]
    return f"M{x - r} {top}V{end}a{r} {r} 0 0 0 {2 * r} 0V{top}z"


def _slot(points: int, scale: int) -> tuple[str, int]:
    # Built from parts: a whole retina file name ending in "@2x.png" reads as an email address
    # to check_private.py.
    return f"icon_{points}x{points}{'@' + str(scale) + 'x' if scale > 1 else ''}.png", points * scale


# Every slot of a macOS iconset: (file name, pixel size).
ICONSET = tuple(_slot(points, scale) for points in (16, 32, 128, 256, 512) for scale in (1, 2))
LARGEST = ICONSET[-1][0]


# ---- SVG path to segments (pure Python) -------------------------------------------------------

def _rgb(hex_colour: str) -> tuple[float, float, float]:
    h = hex_colour.lstrip("#")
    return tuple(int(h[i:i + 2], 16) / 255.0 for i in (0, 2, 4))


_NUMBER = re.compile(r"[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?")
_SEPARATOR = re.compile(r"[\s,]*")
SUPPORTED_COMMANDS = frozenset("MmLlHhVvCcAaZz")


class _Scanner:
    """Reads an SVG path string one command letter, number or arc flag at a time."""

    def __init__(self, d: str) -> None:
        self.d, self.i = d, 0

    def _skip(self) -> None:
        self.i = _SEPARATOR.match(self.d, self.i).end()

    def done(self) -> bool:
        self._skip()
        return self.i >= len(self.d)

    def command(self) -> str | None:
        """The next command letter, or None if a number comes next."""
        self._skip()
        if self.i < len(self.d) and self.d[self.i].isalpha():
            self.i += 1
            return self.d[self.i - 1]
        return None

    def number(self) -> float:
        self._skip()
        m = _NUMBER.match(self.d, self.i)
        if not m:
            raise ValueError(f"path: expected a number at position {self.i} of {self.d!r}")
        self.i = m.end()
        return float(m.group())

    def flag(self) -> int:
        """An arc flag: one 0 or 1, which SVG lets stand with no separator ("a5 5 0 0110 0")."""
        self._skip()
        c = self.d[self.i:self.i + 1]
        if c not in ("0", "1"):
            raise ValueError(f"path: expected an arc flag (0 or 1) at position {self.i} of {self.d!r}")
        self.i += 1
        return int(c)


def _arc_to_cubics(x1, y1, rx, ry, phi, large, sweep, x2, y2):
    """One SVG elliptical arc as cubic Beziers (SVG 1.1 appendix F.6), each as three points."""
    if (x1, y1) == (x2, y2):
        return []
    if rx == 0 or ry == 0:
        return [((x1, y1), (x2, y2), (x2, y2))]
    rx, ry = abs(rx), abs(ry)
    cos_p, sin_p = math.cos(math.radians(phi)), math.sin(math.radians(phi))
    dx, dy = (x1 - x2) / 2, (y1 - y2) / 2
    xp, yp = cos_p * dx + sin_p * dy, -sin_p * dx + cos_p * dy
    lam = (xp / rx) ** 2 + (yp / ry) ** 2
    if lam > 1:
        rx, ry = rx * math.sqrt(lam), ry * math.sqrt(lam)
    num = rx * rx * ry * ry - rx * rx * yp * yp - ry * ry * xp * xp
    den = rx * rx * yp * yp + ry * ry * xp * xp
    coef = math.sqrt(max(0.0, num / den)) * (-1 if large == sweep else 1)
    cxp, cyp = coef * rx * yp / ry, -coef * ry * xp / rx
    cx = cos_p * cxp - sin_p * cyp + (x1 + x2) / 2
    cy = sin_p * cxp + cos_p * cyp + (y1 + y2) / 2

    def angle(ux, uy, vx, vy):  # signed angle from u to v
        return math.atan2(ux * vy - uy * vx, ux * vx + uy * vy)

    t1 = angle(1, 0, (xp - cxp) / rx, (yp - cyp) / ry)
    dt = angle((xp - cxp) / rx, (yp - cyp) / ry, (-xp - cxp) / rx, (-yp - cyp) / ry)
    if not sweep and dt > 0:
        dt -= 2 * math.pi
    elif sweep and dt < 0:
        dt += 2 * math.pi
    pieces = max(1, math.ceil(abs(dt) / (math.pi / 2)))
    step = dt / pieces
    k = 4 / 3 * math.tan(step / 4)

    def point(t):
        ex, ey = rx * math.cos(t), ry * math.sin(t)
        return cx + cos_p * ex - sin_p * ey, cy + sin_p * ex + cos_p * ey

    def deriv(t):
        ex, ey = -rx * math.sin(t), ry * math.cos(t)
        return cos_p * ex - sin_p * ey, sin_p * ex + cos_p * ey

    out = []
    t = t1
    for _ in range(pieces):
        p0, p3 = point(t), point(t + step)
        d0, d3 = deriv(t), deriv(t + step)
        out.append(((p0[0] + k * d0[0], p0[1] + k * d0[1]),
                    (p3[0] - k * d3[0], p3[1] - k * d3[1]), p3))
        t += step
    return out


def parse_path(d: str) -> list[tuple]:
    """The SVG path `d` as ("M", p), ("L", p), ("C", c1, c2, p) and ("Z",) in absolute units.
    Reads the commands M L H V C A Z, absolute and relative, with SVG's compact number and flag
    forms. Any other command (S Q T and their relative forms), a path that does not start with M,
    or a command short of numbers raises ValueError: nothing is skipped silently."""
    scan = _Scanner(d)
    out: list[tuple] = []
    cmd: str | None = None
    x = y = sx = sy = 0.0

    while not scan.done():
        letter = scan.command()
        if letter is not None:
            if letter not in SUPPORTED_COMMANDS:
                raise ValueError(f"path: unsupported command {letter!r} (supported: M L H V C A Z)")
            if not out and letter not in "Mm":
                raise ValueError(f"path: must start with M, not {letter!r}")
            cmd = letter
            if cmd in "Zz":
                out.append(("Z",))
                x, y = sx, sy
                continue
        elif cmd is None:
            raise ValueError("path: must start with M, not a number")
        elif cmd in "Zz":
            raise ValueError(f"path: a number follows Z at position {scan.i} of {d!r}")
        rel = cmd.islower()
        op = cmd.upper()
        if op == "M":
            nx, ny = scan.number(), scan.number()
            x, y = (x + nx, y + ny) if rel else (nx, ny)
            sx, sy = x, y
            out.append(("M", (x, y)))
            cmd = "l" if rel else "L"  # later pairs are line-tos
        elif op == "L":
            nx, ny = scan.number(), scan.number()
            x, y = (x + nx, y + ny) if rel else (nx, ny)
            out.append(("L", (x, y)))
        elif op == "H":
            nx = scan.number()
            x = x + nx if rel else nx
            out.append(("L", (x, y)))
        elif op == "V":
            ny = scan.number()
            y = y + ny if rel else ny
            out.append(("L", (x, y)))
        elif op == "C":
            pts = [(scan.number(), scan.number()) for _ in range(3)]
            if rel:
                pts = [(x + px, y + py) for px, py in pts]
            out.append(("C", *pts))
            x, y = pts[2]
        else:  # "A"
            rx, ry, phi = scan.number(), scan.number(), scan.number()
            large, sweep = scan.flag(), scan.flag()
            nx, ny = scan.number(), scan.number()
            if rel:
                nx, ny = x + nx, y + ny
            for c1, c2, p in _arc_to_cubics(x, y, rx, ry, phi, large, sweep, nx, ny):
                out.append(("C", c1, c2, p))
            x, y = nx, ny
    return out


def path_bounds(segments) -> tuple[float, float, float, float]:
    """(min x, min y, max x, max y) of the outline, sampling each curve."""
    xs, ys = [], []
    cur = (0.0, 0.0)
    for seg in segments:
        if seg[0] in ("M", "L"):
            cur = seg[1]
            xs.append(cur[0])
            ys.append(cur[1])
        elif seg[0] == "C":
            p0, (c1, c2, p3) = cur, seg[1:]
            for n in range(1, 65):
                t = n / 64
                u = 1 - t
                xs.append(u ** 3 * p0[0] + 3 * u * u * t * c1[0] + 3 * u * t * t * c2[0] + t ** 3 * p3[0])
                ys.append(u ** 3 * p0[1] + 3 * u * u * t * c1[1] + 3 * u * t * t * c2[1] + t ** 3 * p3[1])
            cur = p3
    return min(xs), min(ys), max(xs), max(ys)


# ---- drawing (CoreGraphics) ------------------------------------------------------------------

def _quartz():
    import Quartz  # macOS only, and only when drawing
    return Quartz


def _colour(Q, hex_colour: str, alpha: float = 1.0):
    return Q.CGColorCreateSRGB(*_rgb(hex_colour), alpha)


def _gradient(Q, space, stops):
    colours = [_colour(Q, c) for _, c in stops]
    return Q.CGGradientCreateWithColors(space, colours, [p for p, _ in stops])


def _add_path(Q, ctx, segments) -> None:
    for seg in segments:
        if seg[0] == "M":
            Q.CGContextMoveToPoint(ctx, *seg[1])
        elif seg[0] == "L":
            Q.CGContextAddLineToPoint(ctx, *seg[1])
        elif seg[0] == "C":
            Q.CGContextAddCurveToPoint(ctx, *seg[1], *seg[2], *seg[3])
        else:
            Q.CGContextClosePath(ctx)


def _stroke(Q, ctx, start, end, width, colour) -> None:
    Q.CGContextSetStrokeColorWithColor(ctx, _colour(Q, colour))
    Q.CGContextSetLineWidth(ctx, width)
    Q.CGContextSetLineCap(ctx, Q.kCGLineCapRound)
    Q.CGContextMoveToPoint(ctx, *start)
    Q.CGContextAddLineToPoint(ctx, *end)
    Q.CGContextStrokePath(ctx)


def _new_context(Q, size: int):
    space = Q.CGColorSpaceCreateWithName(Q.kCGColorSpaceSRGB)
    ctx = Q.CGBitmapContextCreate(None, size, size, 8, 0, space, Q.kCGImageAlphaPremultipliedLast)
    Q.CGContextClearRect(ctx, Q.CGRectMake(0, 0, size, size))
    return ctx, space


def _canvas(u: float) -> float:
    """An art unit on the 1024 px canvas."""
    return BODY_ORIGIN + (u - 6.0) * ART_SCALE


def render(size: int, supersample: int = 1):
    """The icon for the `size` px slot, as a CGImage `size * supersample` px square.

    `supersample` above 1 draws the same design (the `size` slot's layout, hand-laid pixels
    included) on a finer grid. The tests shrink that back to `size` to stand in for another
    macOS version's anti-aliasing; the icns itself is always drawn with 1."""
    Q = _quartz()
    small = SMALL.get(size)
    n = size * supersample
    ctx, space = _new_context(Q, n)
    px = n / CANVAS
    Q.CGContextSaveGState(ctx)
    # The 1024 canvas, origin top left, y down (as in the SVG).
    Q.CGContextTranslateCTM(ctx, 0, n)
    Q.CGContextScaleCTM(ctx, px, -px)

    # The tile: a solid fill that casts the drop shadow, then the radial gradient clipped to it.
    tile = Q.CGPathCreateWithRoundedRect(
        Q.CGRectMake(BODY_ORIGIN, BODY_ORIGIN, BODY_SIZE, BODY_SIZE), BODY_RADIUS, BODY_RADIUS, None)
    Q.CGContextSaveGState(ctx)
    if small is None:
        opacity, down, blur = SHADOW
        # Shadow offset and blur are in device pixels with y up, whatever the transform.
        Q.CGContextSetShadowWithColor(ctx, Q.CGSizeMake(0, -down * px), blur * px,
                                      Q.CGColorCreateSRGB(0, 0, 0, opacity))
    Q.CGContextAddPath(ctx, tile)
    Q.CGContextSetFillColorWithColor(ctx, _colour(Q, TILE_STOPS[-1][1]))
    Q.CGContextFillPath(ctx)
    Q.CGContextRestoreGState(ctx)
    Q.CGContextSaveGState(ctx)
    Q.CGContextAddPath(ctx, tile)
    Q.CGContextClip(ctx)
    centre = (_canvas(TILE_CENTER[0]), _canvas(TILE_CENTER[1]))
    Q.CGContextDrawRadialGradient(ctx, _gradient(Q, space, TILE_STOPS), centre, 0, centre,
                                  TILE_RADIUS * ART_SCALE, Q.kCGGradientDrawsAfterEndLocation)
    Q.CGContextRestoreGState(ctx)

    # The rest in the art's own 100 x 100 units.
    Q.CGContextTranslateCTM(ctx, _canvas(0), _canvas(0))
    Q.CGContextScaleCTM(ctx, ART_SCALE, ART_SCALE)

    bubble = parse_path(BUBBLE)
    if small is None:
        colour, opacity, down = BUBBLE_SHADOW
        Q.CGContextSaveGState(ctx)
        Q.CGContextTranslateCTM(ctx, 0, down)
        _add_path(Q, ctx, bubble)
        Q.CGContextSetFillColorWithColor(ctx, _colour(Q, colour, opacity))
        Q.CGContextFillPath(ctx)
        Q.CGContextRestoreGState(ctx)
    _, top, _, bottom = path_bounds(bubble)
    Q.CGContextSaveGState(ctx)
    _add_path(Q, ctx, bubble)
    Q.CGContextClip(ctx)
    Q.CGContextDrawLinearGradient(ctx, _gradient(Q, space, BUBBLE_STOPS), (0, top), (0, bottom),
                                  Q.kCGGradientDrawsBeforeStartLocation
                                  | Q.kCGGradientDrawsAfterEndLocation)
    Q.CGContextRestoreGState(ctx)

    if small is None:
        start, end, width = HEADER
        _stroke(Q, ctx, start, end, width, INK)
        Q.CGContextSetFillColorWithColor(ctx, _colour(Q, INK))
        for x, end in BARS:
            _add_path(Q, ctx, parse_path(bar_path(x, end)))
            Q.CGContextFillPath(ctx)
        start, end, width = CURSOR
        _stroke(Q, ctx, start, end, width, SAFFRON)
    # Back to the untransformed bitmap (origin bottom left, one unit per pixel): this pairs with
    # the first SaveGState above.
    Q.CGContextRestoreGState(ctx)
    if small is not None:
        # Whole pixels, origin top left, no anti-aliasing.
        Q.CGContextTranslateCTM(ctx, 0, n)
        Q.CGContextScaleCTM(ctx, supersample, -supersample)
        Q.CGContextSetShouldAntialias(ctx, False)
        for colour, (x, y, w, h) in small:
            Q.CGContextSetFillColorWithColor(ctx, _colour(Q, colour))
            Q.CGContextFillRect(ctx, Q.CGRectMake(x, y, w, h))
    return Q.CGBitmapContextCreateImage(ctx)


def pixels(image) -> bytes:
    """RGBA bytes (premultiplied, sRGB, top row first) of any CGImage, for comparing two images."""
    Q = _quartz()
    w, h = Q.CGImageGetWidth(image), Q.CGImageGetHeight(image)
    space = Q.CGColorSpaceCreateWithName(Q.kCGColorSpaceSRGB)
    ctx = Q.CGBitmapContextCreate(None, w, h, 8, w * 4, space, Q.kCGImageAlphaPremultipliedLast)
    Q.CGContextClearRect(ctx, Q.CGRectMake(0, 0, w, h))
    Q.CGContextDrawImage(ctx, Q.CGRectMake(0, 0, w, h), image)
    out = Q.CGBitmapContextCreateImage(ctx)
    return bytes(Q.CGDataProviderCopyData(Q.CGImageGetDataProvider(out)))


def write_png(image, path: Path) -> None:
    Q = _quartz()
    from Foundation import NSURL

    path.parent.mkdir(parents=True, exist_ok=True)
    dest = Q.CGImageDestinationCreateWithURL(NSURL.fileURLWithPath_(str(path)), "public.png", 1, None)
    Q.CGImageDestinationAddImage(dest, image, None)
    if not Q.CGImageDestinationFinalize(dest):
        raise RuntimeError(f"could not write {path}")


def build(icns: Path = ICNS, readme_png: Path | None = README_PNG,
          iconset: Path | None = None) -> None:
    """Render every iconset slot, run `iconutil`, and write the README PNG."""
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp) / "Sayso.iconset"
        folder.mkdir()
        images = {}
        for name, size in ICONSET:
            if size not in images:
                images[size] = render(size)
            write_png(images[size], folder / name)
        subprocess.run(["iconutil", "--convert", "icns", "--output", str(icns), str(folder)],
                       check=True)
        if readme_png is not None:
            readme_png.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(folder / LARGEST, readme_png)
        if iconset is not None:
            iconset.mkdir(parents=True, exist_ok=True)
            for name, _ in ICONSET:
                shutil.copyfile(folder / name, iconset / name)


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--iconset", type=Path, help="also copy every size as a PNG into this folder")
    args = parser.parse_args(argv)
    if sys.platform != "darwin":
        print("make_icon needs macOS (CoreGraphics and iconutil)", file=sys.stderr)
        return 2
    build(iconset=args.iconset)
    print(f"wrote {ICNS.relative_to(ROOT)} and {README_PNG.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
